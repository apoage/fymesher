"""FYM-FS6 scene engine: the function search on a FUSED scene (run.py --engine terms --split parts; opt-in).

1. split (scene_split.py): soup crumbs (small components) -> grouped by proximity into ONE unexplained region; every
   other component -> seeds at its concave creases (minima rule) + facet neighbourhoods as proposal subsets;
2. search: every seed is explained by terms.search with the CSG-aware loss (region hint "skin": term surface buried in
   the input solid is free; the rest is measured against the whole visible skin), loss unit max(h, NOISE_UNIT_K x the
   input's noise allowance) and the exchange step;
3. ownership: every skin face goes to the nearest accepted term within the noise allowance (VSA assignment step);
   unexplained islands that lie within ABSORB_K allowances of a term are the rounded union seams (absorbed); the rest
   are residual regions;
4. per level: the terms are drawn at the level; the residual regions + crumbs become ONE closed residual solid (the
   input solid near the unexplained surface, reaching RESIDUAL_DILATE_CELLS cells into the terms so the union
   welds; crumbs thickened to a shell) on a grid (manifold3d level_set, marching tetrahedra), cooked by
   `fymesher voxel --faces n` at its share of the budget, and everything is joined by an EXACT union (manifold3d):
   one watertight object with re-triangulated seams (terms that miss each other across a gap the input fills are
   welded first by small convex solids: _weld_solids; two bodies the input itself keeps apart stay two). The residual share is iterated (bounded) until the union lands
   within BUDGET_BAND of the budget; terms are coarsened when they alone do not fit; else the level declines (exit 10).

Without manifold3d: no exact union and no level set; the level FALLS BACK to `fymesher voxel --faces <budget>` of the
concatenated closed terms + the raw residual faces (a voxel union of everything: watertight, but the term topology
is lost); program.json says so.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
from scipy import ndimage
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

import scene_split as SS
import terms as T

MAX_SEEDS = 12
FLIP_PLANAR = True             # FYM-FS8: Lawson flips between coplanar triangles before the quad pairing
GRID_BOXES = True              # FYM-FS8: box terms drawn as quad lattices in scene mode (scene_boxgrid.py)
GRID_MIN_BUDGET = 1000         # ... from this budget up; under it FS6's emission (a 9-box crate at 300 went over budget)
SEED_NORMAL_DEG = 45.0         # ... incl. its faces another term owns with a normal off that term's by more than this
COMPONENT_RULE_MIN_SHARE = 0.25  # ... only on a component holding at least this share of the scene's area
COMPONENT_MIN_EXPLAINED = 0.25  # FYM-FS8 step 6: terms explaining less of a component (no template) are declined
TEMPLATE_OWNS_SEED = True      # FYM-FS8: the unowned faces of a template's accepted seed are the template's
SEED_SEARCH_MIN_SHARE = 0.01   # seeds under 1 % of their component's area are not searched (they stay unexplained)
EXPENSIVE_MIN_SHARE = 0.10     # FS3 deformed / horn only on seeds holding >= 10 % of the component area
NOISE_UNIT_K = 3.0             # loss unit = max(h, 3 sigma)
OWN_TOL_H = 3.0                # ownership tolerance = max(3 h, OWN_TOL_SIGMA sigma, OWN_TOL_REL x term size)
OWN_TOL_SIGMA = 4.0
OWN_TOL_REL = 0.03             # ... relative to the term's own size (a light sculpt moves a big part more)
ABSORB_K = 2.5                 # an unexplained island whose faces all lie within ABSORB_K x own tol of a term: a seam
BOX_FLAT_MIN = 0.2             # a box term must keep a flat face: bevel <= (1 - this) x its smallest half extent
RESIDUAL_DILATE_CELLS = 3
RESIDUAL_DEEP_CELLS = 30       # the residual reaches this far (cells) from its own region into the terms (only where hidden inside a term)
RESIDUAL_FINE_COOK = False     # FYM-FS8 step 4 (OFF: measured worse on v2 1500: soup mean 0.0151 vs 0.0126, head double walls 45 vs 22): residual cooked at RESIDUAL_COOK_CELL_K x its solid cell, then QEM
RESIDUAL_COOK_CELL_K = 0.5
RESIDUAL_CELL_RES = 0.35      # residual grid cell = this x the level resolution (at least h)
RESIDUAL_MIN_PIECE = 0.02      # residual pieces under 2 % of their cluster's largest piece are dropped (reported)
FLOAT_DROP_SHARE = 0.01        # after the union: pieces under 1 % of the area that float free are dropped (reported)
WELD_DIRS = 4                  # FYM-FIX339: support directions per side of a weld solid (more: more seam triangles)
WELD_SEG_SAMPLES = 7           # ... points tested on a segment across a gap: all inside the input, else no weld there
WELD_CLUSTER = 1.0 / 48.0      # ... near points closer than this x diag (at the middle of their gap) share one weld solid
WELD_AIR_SHARE = 0.02          # ... at most this share of a weld solid's volume may lie outside the input (rule (c) there)
WELD_AIR_SAMPLES = 2000        # ... (that share is measured on this many points, fixed seed)
WELD_SPLITS = 3                # ... a cluster that takes no weld is halved at most this many times over
RESIDUAL_BRIDGE_CELLS = 5      # ... and across the junction within this many cells of the residual
CRUMB_CLOSE = 0.02             # crumbs are closed into one blob with this radius (x diag; at most 12 cells)
RESIDUAL_MAX_CELLS = 3_000_000
BUDGET_BAND = 0.02
BUDGET_TRIES = 12
BUDGET_SHRINK = 0.1           # a stalled over-budget secant step shrinks the residual share by 10 %
COARSEN_STEPS = 6
TERM_REFINE_STEPS = 8          # terms refined at most 8 x by TERM_REFINE_FACTOR towards their area share of the budget
TERM_REFINE_FACTOR = 1.4


def _sub(V: np.ndarray, F: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    Fm = F[mask]
    used, inv = np.unique(Fm, return_inverse=True)
    return V[used], inv.reshape(Fm.shape).astype(np.int64), used


def _save_obj(path: Path, V: np.ndarray, F: np.ndarray) -> None:
    with open(path, "w") as f:
        f.write("".join(f"v {x:.9g} {y:.9g} {z:.9g}\n" for x, y, z in V))
        f.write("".join(f"f {a + 1} {b + 1} {c + 1}\n" for a, b, c in F))


def families() -> dict[str, T.TermFamily]:
    """The search families + FS4's template family (tried on declined seeds; its fit is an open partial surface, so
    it is RECOGNISED (owns its faces) but not drawn into the union: its geometry is cooked with the residual)."""
    fam = dict(T.families())
    try:
        from terms.template import TemplateTerm
        fam["template"] = TemplateTerm()
    except Exception:   # the template library is optional: no template, the seed stays unexplained
        pass
    return fam


def _solid(t: dict[str, Any]) -> bool:
    """A term drawn into the union as a solid: every analytic term; a template only when FYM-FS9 draws it as a closed
    head cage at this level (`cage_solid`, set per level by emit_scene_level; never during the analysis)."""
    return t["family"] != "template" or bool(t.get("cage_solid"))


def _solid_emission(fam, t: dict[str, Any], level) -> tuple[np.ndarray, np.ndarray]:
    """V, F of a solid term at `level`; a cage-drawn template gives its finest cage (the depth / union references)."""
    if t["family"] == "template":
        import scene_head as SH
        V, F, _, _ = SH.cage_part(t["cage_ref"])
        return V, F
    em = fam[t["family"]].emit(t["params"], level)
    return np.asarray(em.V, float), np.asarray(em.F, np.int64)


def _term_size(fam: T.TermFamily, params: dict[str, Any]) -> float:
    if fam.name == "template":
        from terms.template import unpack
        Vt = unpack(params["V_hi"])
        return float(np.linalg.norm(Vt.max(0) - Vt.min(0)))
    em = fam.emit(params, T.Level("size", None, 1e9))
    return float(np.linalg.norm(em.V.max(0) - em.V.min(0))) if len(em.V) else 0.0


def analyse_scene(V: np.ndarray, F: np.ndarray, vis: np.ndarray | None, log=None) -> dict[str, Any]:
    from fym_io import mesh_components
    fam = families()
    V = np.asarray(V, float)
    F = np.asarray(F, np.int64)
    diag = float(np.linalg.norm(V.max(0) - V.min(0)))
    _, fa = SS.face_normals_areas(V, F)
    _, cl = mesh_components(V, F)
    nc = int(cl.max()) + 1 if len(cl) else 0     # face components (unreferenced vertices count none)
    crumb, grp = SS.crumb_groups(V, F, cl, diag)
    owner = np.full(len(F), -1, np.int64)
    owner[crumb[cl]] = -2
    terms: list[dict[str, Any]] = []
    comps: list[dict[str, Any]] = []
    for c in [int(x) for x in np.argsort(-np.bincount(cl, weights=fa, minlength=nc)) if not crumb[x]]:
        fm = cl == c
        idx = np.nonzero(fm)[0]
        Vm, Fm, _ = _sub(V, F, fm)
        e = np.linalg.norm(Vm[Fm[:, [1, 2, 0]]] - Vm[Fm], axis=2)
        h = min(float(np.median(e)), diag / 256.0)
        sig = SS.noise_allowance(Vm, Fm)
        unit = max(h, NOISE_UNIT_K * sig)
        cdiag = float(np.linalg.norm(Vm.max(0) - Vm.min(0)))
        skin = T.SolidSkin(Vm, Fm, max(2 * h, 3 * sig), max(2 * h, cdiag / 32))
        skin.enable_gwn(Vm, Fm)
        sd = SS.concave_seeds(Vm, Fm)
        _, fam_ = SS.face_normals_areas(Vm, Fm)
        ctot = float(fam_.sum())
        comp_terms: list[int] = []
        seeds_doc = []
        for i in range(min(sd["n_seeds"], MAX_SEEDS)):
            # the CORE of the seed (crease bands and unsearched crumbs of the fused skin left out): the CSG-aware
            # loss measures the term against the whole skin, so the missing band costs nothing, while soup fused
            # into the band would cost the part its acceptance
            sm = sd["core"] == i
            share = float(fam_[sd["seed"] == i].sum() / ctot)
            row: dict[str, Any] = {"seed": i, "area_share": round(share, 4), "faces": int(sm.sum())}
            if share < SEED_SEARCH_MIN_SHARE:
                row["searched"] = False
                seeds_doc.append(row)
                continue
            Vr, Fr, _ = _sub(Vm, Fm, sm)
            pm = SS.facet_neighbourhoods(Vr, Fr)
            vr = None if vis is None else np.asarray(vis)[idx][sm]
            reg = T.Region(Vr, Fr, vr, h, {"skin": skin, "loss_unit": unit, "proposal_masks": pm, "extended": True})
            # cheap families first (with the exchange step); FS3's expensive families only when that declines, and
            # the lower objective wins (an expensive single term must not pre-empt a two-part program in round 1)
            prog = T.search(reg, expensive=False)
            if not prog.accepted and share >= EXPENSIVE_MIN_SHARE:
                prog_x = T.search(reg, expensive=True)
                if prog_x.accepted or prog_x.loss < prog.loss:
                    prog = prog_x
            if not prog.accepted and "template" in fam and share >= SEED_SEARCH_MIN_SHARE:
                # FS4's template on the FLOOD-FILLED seed (the template's own prefilter needs a closed-ish patch; the
                # core seed's cut band reads as holes); its accept gates decide, nothing scene-specific
                Vs_, Fs_, _ = _sub(Vm, Fm, sd["seed"] == i)
                reg_t = T.Region(Vs_, Fs_, None, 0.0, {})
                tf = fam["template"]
                for cand in tf.propose(reg_t):
                    ft = tf.fit(cand, reg_t)
                    row.setdefault("template", []).append({"template": cand.params["template"],
                                                           "prefilter": reg_t._cache.get("tpl_prefilter"),
                                                           **{k: ft.params.get("report", {}).get(k) for k in
                                                              ("accepted", "decline_reasons", "support_share", "partial")}})
                    # the template's own gates AND the common accept line (loss <= ACCEPT_LOSS h), like every term
                    if math.isfinite(ft.loss) and ft.loss <= T.ACCEPT_LOSS:
                        prog = T.Program([ft], float(ft.loss), np.ones(len(Fs_)), True)
                        break
                    if math.isfinite(ft.loss):
                        row["template"][-1]["over_accept_line"] = round(float(ft.loss), 4)
                if "template" not in row:
                    row["template"] = [{"prefilter": reg_t._cache.get("tpl_prefilter")}]
            bad = [w for w in (_identifiable(t.family, t.params) or _closed_solid(fam[t.family], t.params, h)
                               for t in prog.terms) if w] if prog.accepted else []
            if bad:
                prog.accepted = False
                row["declined_why"] = bad
            row.update(searched=True, accepted=bool(prog.accepted), loss=round(float(prog.loss), 4),
                       explained=round(float(prog.explained.mean()), 4), proposal_masks=len(pm),
                       terms=[t.family for t in prog.terms])
            if log:
                log(f"seed {i} share {share:.3f}: {'ACCEPTED' if prog.accepted else 'declined'} loss {prog.loss:.2f} "
                    + ", ".join(fam[t.family].describe(t.params)[:80] for t in prog.terms))
            if prog.accepted:
                for t in prog.terms:
                    comp_terms.append(len(terms))
                    terms.append({"id": len(terms), "family": t.family, "params": t.params, "fit": t,
                                  "component": c, "seed": i, "loss_h": float(t.loss), "loss_parts": t.parts,
                                  "math": fam[t.family].describe(t.params), "size": _term_size(fam[t.family], t.params)})
            seeds_doc.append(row)
        own = _ownership(Vm, Fm, terms, comp_terms, fam, h, sig, cdiag)
        # VSA fitting step (one Lloyd iteration): every term is refitted on the faces it owns (its own family, the
        # same extended parameters and CSG-aware loss); the refit replaces it when its loss on those faces is lower
        refits = 0
        for tid in comp_terms:
            m = own == tid
            if m.sum() < 50 or not _solid(terms[tid]):
                continue
            Vo_, Fo_, _ = _sub(Vm, Fm, m)
            reg_o = T.Region(Vo_, Fo_, None, h, {"skin": skin, "loss_unit": unit, "extended": True})
            f_ = fam[terms[tid]["family"]]
            old = f_.scored(terms[tid]["params"], reg_o)
            best = old
            for cand in f_.propose(reg_o):
                ft = f_.fit(cand, reg_o)
                if math.isfinite(ft.loss) and ft.loss < best.loss - 1e-9 and not _identifiable(f_.name, ft.params):
                    best = ft
            if best is not old:
                refits += 1
                terms[tid].update(params=best.params, fit=best, loss_h=float(best.loss), loss_parts=best.parts,
                                  math=f_.describe(best.params), size=_term_size(f_, best.params), refit=True)
                if log:
                    log(f"refit term {tid}: {old.loss:.2f} -> {best.loss:.2f}: {terms[tid]['math'][:100]}")
        if refits:
            own = _ownership(Vm, Fm, terms, comp_terms, fam, h, sig, cdiag)
        # FYM-FS8: a template is accepted on its FLOOD-FILLED seed (the whole region under the common accept line), so
        # that region's faces no other term owns are its own (an open face mask owns the head behind it too)
        for tid in comp_terms:
            if terms[tid]["family"] == "template" and TEMPLATE_OWNS_SEED:
                seed_m = sd["seed"] == terms[tid]["seed"]
                own[seed_m & (own == -1)] = tid
                # ... and its faces another term owns only by distance, with a normal that disagrees with that term's
                # surface (VSA's L2,1 normal metric, Cohen-Steiner et al. 2004): the head where it enters the cube
                for oid in sorted(set(own[seed_m & (own >= 0) & (own != tid)].tolist())):
                    m = seed_m & (own == oid)
                    bad = _normal_disagrees(Vm, Fm, m, terms[oid], fam, h)
                    own[np.flatnonzero(m)[bad]] = tid
        # FYM-FS8 step 6: a component whose accepted terms (no template among them) explain under
        # COMPONENT_MIN_EXPLAINED of its area is an organic body with a few part-like pieces (the armadillo's limbs
        # as revolves: measured worse than no terms at 1500); its terms are declined and it goes whole to the residual
        declined_cov = None
        cov = low_coverage(fam_, own, [terms[t]["family"] for t in comp_terms], ctot / max(float(fa.sum()), 1e-30))
        if cov is not None and comp_terms == list(range(comp_terms[0], len(terms))):
            declined_cov = {"explained": round(cov, 4), "families": [terms[t]["family"] for t in comp_terms]}
            if log:
                log(f"component {c}: terms explain {cov:.3f} < {COMPONENT_MIN_EXPLAINED} of it: "
                    f"{declined_cov['families']} declined (the component goes to the residual)")
            del terms[comp_terms[0]:]
            own[:] = -1
            comp_terms = []
        owner[idx] = own
        comps.append({"component": c, "declined_low_coverage": declined_cov,
                      "faces": int(len(Fm)), "h": h, "noise_sigma": sig, "loss_unit": unit,
                      "skin_buried_tol": skin.buried_tol, "seeds": seeds_doc, "n_seeds": sd["n_seeds"],
                      "crease_band_share": round(float(fam_[sd["band"]].sum() / ctot), 4), "terms": comp_terms,
                      "skin": skin, "idx": idx})
    return {"V": V, "F": F, "fa": fa, "diag": diag, "area": float(fa.sum()), "cl": cl, "crumb": crumb, "grp": grp,
            "owner": owner, "terms": terms, "comps": comps}


def low_coverage(face_area: np.ndarray, own: np.ndarray, families: list[str], scene_share: float = 1.0) -> float | None:
    """FYM-FS8 step 6 discriminator: the explained area share of a component when its accepted terms must be
    declined (terms present, no template among them, the component holds >= COMPONENT_RULE_MIN_SHARE of the scene
    = a main body, and its explained share < COMPONENT_MIN_EXPLAINED); else None. A small piece of a multi-part
    asset (a helmet's strap with a cylinder on it) keeps its terms."""
    if (not families or COMPONENT_MIN_EXPLAINED <= 0 or "template" in families
            or scene_share < COMPONENT_RULE_MIN_SHARE):
        return None
    cov = float(face_area[own >= 0].sum() / max(float(face_area.sum()), 1e-30))
    return cov if cov < COMPONENT_MIN_EXPLAINED else None


def _normal_disagrees(Vm: np.ndarray, Fm: np.ndarray, mask: np.ndarray, t: dict, fam: dict, h: float) -> np.ndarray:
    """Per face in `mask`: True when its normal is more than SEED_NORMAL_DEG off the normal of the nearest face of the
    term's surface."""
    em = fam[t["family"]].emit(t["params"], T.Level("own", None, 0.5 * h))
    Ve, Fe = np.asarray(em.V, float), np.asarray(em.F, np.int64)
    ne = np.cross(Ve[Fe[:, 1]] - Ve[Fe[:, 0]], Ve[Fe[:, 2]] - Ve[Fe[:, 0]])
    ne /= np.maximum(np.linalg.norm(ne, axis=1), 1e-30)[:, None]
    Fq = Fm[mask]
    nq = np.cross(Vm[Fq[:, 1]] - Vm[Fq[:, 0]], Vm[Fq[:, 2]] - Vm[Fq[:, 0]])
    nq /= np.maximum(np.linalg.norm(nq, axis=1), 1e-30)[:, None]
    # nearest emitted face by its densely sampled points (centroids + vertices of a fine emission)
    P = np.vstack([Ve[Fe].mean(1)] + [Ve[Fe[:, k]] * 0.75 + Ve[Fe].mean(1) * 0.25 for k in range(3)])
    lab = np.tile(np.arange(len(Fe)), 4)
    _, j = cKDTree(P).query(Vm[Fq].mean(1))
    return (nq * ne[lab[j]]).sum(1) < math.cos(math.radians(SEED_NORMAL_DEG))


def _identifiable(family: str, params: dict) -> str | None:
    """None when the term is what its family says; else why not. A box whose all-edge bevel eats its smallest half
    extent has no flat face left on that axis: a rounded blob (soup) that the box family must not claim (the bevel
    parameter and the extent are then not separately identifiable; S1b)."""
    if family == "box":
        r = float(params.get("bevel", 0.0))
        if r > (1.0 - BOX_FLAT_MIN) * min(float(x) for x in params["half"]):
            return f"box bevel r={r:.4g} leaves no flat face (smallest half {min(params['half']):.4g}): a blob, not a box"
    return None


def _closed_solid(fam_t: T.TermFamily, params: dict, h: float) -> str | None:
    """None when the term's emission is a closed manifold solid (the exact union takes it) or manifold3d is absent
    (the fallback cooks everything anyway); else why not: such a term is not accepted in scene mode (its seed is
    cooked with the residual)."""
    if fam_t.name == "template":
        return None          # recognised only; never drawn into the union
    try:
        import manifold3d  # noqa: F401
    except ImportError:
        return None
    try:
        em = fam_t.emit(params, T.Level("solid", None, 2.0 * h))
        _manifold(np.asarray(em.V, float), np.asarray(em.F, np.int64))
    except Exception as e:     # manifold3d raises its own error type for a non-manifold mesh
        return f"{fam_t.name} emission is not a closed manifold solid ({str(e)[:60]})"
    return None


def _ownership(Vm, Fm, terms, comp_terms, fam, h, sig, cdiag) -> np.ndarray:
    """VSA assignment step: each face -> the accepted term with the smallest distance / tolerance, when within its
    tolerance; unexplained islands lying within ABSORB_K tolerances of a term are union seams (absorbed)."""
    own = np.full(len(Fm), -1, np.int64)
    if not comp_terms:
        return own
    cen = Vm[Fm].mean(1)
    D = np.full((len(Fm), len(comp_terms)), np.inf)
    tols = []
    for j, tid in enumerate(comp_terms):
        t = terms[tid]
        em = fam[t["family"]].emit(t["params"], T.Level("own", None, 0.5 * h))
        D[:, j] = T.point_mesh_distance(cen, em.V, np.asarray(em.F, np.int64), max(2 * h, cdiag / 32), k=T.LOSS_K)
        tols.append(max(OWN_TOL_H * h, OWN_TOL_SIGMA * sig, OWN_TOL_REL * t["size"]))
        terms[tid]["own_tol"] = tols[-1]
    tols = np.asarray(tols)
    j = np.argmin(D / tols[None, :], axis=1)
    dmin = D[np.arange(len(Fm)), j]
    tol = tols[j]
    own = np.where(dmin <= tol, np.asarray(comp_terms)[j], -1)
    A = SS.face_adjacency(Fm)
    un = own < 0
    if un.any():
        from scipy.sparse.csgraph import connected_components
        n_i, lab = connected_components(A[un][:, un], directed=False)
        ui = np.nonzero(un)[0]
        worst = np.zeros(n_i)
        np.maximum.at(worst, lab, dmin[ui] / tol[ui])
        ab = worst[lab] <= ABSORB_K
        own[ui[ab]] = np.asarray(comp_terms)[j[ui[ab]]]
    return own


def scene_doc(an: dict[str, Any]) -> dict[str, Any]:
    fa, owner = an["fa"], an["owner"]
    tot = float(fa.sum())
    def lean(t):   # a template's packed vertex arrays stay out of program.json
        p = t["params"]
        return p if _solid(t) else {k: v for k, v in p.items() if k not in ("V_hi", "keep_q", "input")}

    terms = [{"id": t["id"], "family": t["family"], "math": t["math"], "params": lean(t), "component": t["component"],
              "drawn": "union" if _solid(t) else "recognised; geometry cooked with the residual (open partial template)",
              "seed": t["seed"], "loss_h": round(t["loss_h"], 4), "loss_parts": {k: round(float(v), 4) for k, v in t["loss_parts"].items()},
              "own_tol": round(float(t.get("own_tol", 0.0)), 6),
              "area_share": round(float(fa[owner == t["id"]].sum() / tot), 4)} for t in an["terms"]]
    comps = [{k: v for k, v in c.items() if k not in ("skin", "idx", "terms")} for c in an["comps"]]
    return {"method": "scene split (minima rule seeds + facet proposals) -> terms.search with the CSG-aware loss -> "
                      "VSA ownership -> residual solid -> fymesher voxel -> exact union",
            "components": comps, "terms": terms, "crumb_components": int(an["crumb"].sum()),
            "crumb_groups": int(len(set(an["grp"][an["grp"] >= 0].tolist()))),
            "explained_area_share": round(float(fa[owner >= 0].sum() / tot), 4),
            "unexplained_area_share": round(float(fa[owner == -1].sum() / tot), 4),
            "crumb_area_share": round(float(fa[owner == -2].sum() / tot), 4)}


def save_face_parts(an: dict[str, Any], path: Path) -> None:
    V, F = an["V"], an["F"]
    np.savez_compressed(path, centroids=V[F].mean(1).astype(np.float32), owner=an["owner"].astype(np.int32),
                        families=np.array([t["family"] for t in an["terms"]] or [""]))


# ---------------------------------------------------------------- residual solid

def _term_depth(an: dict[str, Any], Q: np.ndarray) -> np.ndarray:
    """Depth of points inside the union of the accepted terms (positive inside; max over the terms)."""
    if "term_skins" not in an:
        fam = T.families()
        sk = []
        h = min((c["h"] for c in an["comps"]), default=an["diag"] / 256)
        for t in filter(_solid, an["terms"]):
            Ve, Fe = _solid_emission(fam, t, T.Level("depth", None, 0.5 * h))
            sk.append(T.SolidSkin(Ve, Fe, 0.0, max(2 * h, an["diag"] / 32)))
        an["term_skins"] = sk
    out = np.full(len(Q), -np.inf)
    for sk in an["term_skins"]:
        d, sgn = sk.query(Q)
        out = np.maximum(out, -sgn * d)
    return out


def _terms_union_manifold(an: dict[str, Any]):
    if "terms_union_m" not in an:
        fam = T.families()
        h = min((c["h"] for c in an["comps"]), default=an["diag"] / 256)
        ps = []
        for t in filter(_solid, an["terms"]):
            ps.append(_solid_emission(fam, t, T.Level("u", None, 0.5 * h)))
        try:
            import manifold3d as m3d
            ms = [_manifold(V, F) for V, F in ps]
            an["terms_union_m"] = (m3d.Manifold.batch_boolean(ms, m3d.OpType.Add) if len(ms) > 1 else ms[0]) if ms else None
        except Exception:
            an["terms_union_m"] = None
    return an["terms_union_m"]


def _face_points(V: np.ndarray, F: np.ndarray, mask: np.ndarray) -> np.ndarray:
    if not mask.any():
        return np.zeros((0, 3))
    Fm = F[mask]
    return np.vstack([V[Fm].mean(1), V[np.unique(Fm)]])


def residual_solid(an: dict[str, Any], log=None, cell_min: float = 0.0) -> list | None:
    """ONE closed residual solid: per cluster of unexplained regions / crumb groups, a grid field (positive inside)
    = max(min(depth inside the input solid, the mask of input-solid cells nearer the unexplained surface than the
    explained one, dilated RESIDUAL_DILATE_CELLS cells into the terms), crumb shell), contoured by manifold3d's level
    set. None when there is nothing unexplained or manifold3d is missing."""
    try:
        import manifold3d as m3d
    except ImportError:
        return None
    V, F, owner = an["V"], an["F"], an["owner"]
    un = (owner == -1) | np.isin(owner, [t["id"] for t in an["terms"] if not _solid(t)])
    cr = owner == -2
    if not (un.any() or cr.any()):
        return None
    comp_of_face = an["cl"]
    pieces = []
    items = []   # (mask of faces, component or None)
    for cinfo in an["comps"]:
        m = un & (comp_of_face == cinfo["component"])
        if m.any():
            from scipy.sparse.csgraph import connected_components
            idx = np.nonzero(m)[0]
            A = SS.face_adjacency(F)[idx][:, idx]
            n_i, lab = connected_components(A, directed=False)
            for k in range(n_i):
                mm = np.zeros(len(F), bool)
                mm[idx[lab == k]] = True
                items.append((mm, cinfo))
    for g in sorted(set(an["grp"][an["grp"] >= 0].tolist())):
        comps_g = np.nonzero(an["grp"] == g)[0]
        items.append((np.isin(comp_of_face, comps_g), None))
    if not items:
        return None
    h_ref = min(c["h"] for c in an["comps"]) if an["comps"] else an["diag"] / 256
    # cluster items by bbox overlap (bounded: <= len(items)^2)
    boxes = []
    for mm, _ in items:
        P = V[np.unique(F[mm])]
        boxes.append((P.min(0), P.max(0)))
    margin = 6 * h_ref
    lab = list(range(len(items)))
    for i in range(len(items)):
        for j in range(i + 1, len(items)):
            if np.all(boxes[i][0] - margin <= boxes[j][1]) and np.all(boxes[j][0] - margin <= boxes[i][1]):
                a, b = lab[i], lab[j]
                lab = [a if x == b else x for x in lab]
    for cid in sorted(set(lab)):
        mem = [i for i in range(len(items)) if lab[i] == cid]
        um = np.zeros(len(F), bool)
        cm = np.zeros(len(F), bool)
        cinfo = None
        for i in mem:
            if items[i][1] is None:
                cm |= items[i][0]
            else:
                um |= items[i][0]
                cinfo = items[i][1]
        lo = np.min([boxes[i][0] for i in mem], axis=0)
        hi = np.max([boxes[i][1] for i in mem], axis=0)
        ext = float((hi - lo).max())
        cell = max(h_ref, ext / 160.0, cell_min)
        deep_c = int(min(RESIDUAL_DEEP_CELLS, math.ceil(0.1 * an["diag"] / cell)))
        pad_c = deep_c + 4
        lo, hi = lo - pad_c * cell, hi + pad_c * cell
        shape = np.ceil((hi - lo) / cell).astype(int) + 1
        while int(np.prod(shape)) > RESIDUAL_MAX_CELLS:
            cell *= 1.25
            shape = np.ceil((hi - lo) / cell).astype(int) + 1
        axes = [lo[i] + cell * np.arange(shape[i]) for i in range(3)]
        X = np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)
        field = np.full(len(X), -np.inf)
        if um.any() and cinfo is not None:
            skin = cinfo["skin"]
            d, sgn = skin.query(X)
            phi_in = -sgn * d                                   # positive inside the input solid
            ci = comp_of_face == cinfo["component"]
            pu = _face_points(V, F, um)
            pe = _face_points(V, F, ci & (owner >= 0) & ~un)
            du = cKDTree(pu).query(X)[0]
            de = cKDTree(pe).query(X)[0] if len(pe) else np.full(len(X), np.inf)
            r0 = ((phi_in > 0) & (du < de)).reshape(shape)
            r = ndimage.binary_dilation(r0, iterations=2) & (phi_in > -cell).reshape(shape)
            # grow DEEP into the terms where that growth is hidden (inside a term by >= 2 cells): the voxel cook may
            # move the residual's cut face, the union must still weld
            dist_r0 = ndimage.distance_transform_edt(~r0)
            band = (dist_r0 <= deep_c) & ~r
            bi = np.nonzero(band.reshape(-1))[0]
            deep = np.zeros(len(X), bool)
            if len(bi):
                depth = _term_depth(an, X[bi])
                near = dist_r0.reshape(-1)[bi] <= RESIDUAL_BRIDGE_CELLS
                # hidden inside a term, or (close to the residual) inside the input around the term surface: the
                # bridge across the junction, so the residual and the term overlap
                deep[bi] = (depth > 2 * cell) | (near & (depth > -2 * cell) & (phi_in[bi] > 0))
            deep = deep.reshape(shape)
            r = r | deep
        else:
            r = np.zeros(tuple(shape), bool)
            deep = np.zeros(tuple(shape), bool)
            phi_in = None
        crumb_zone = np.zeros(tuple(shape), bool)
        if cm.any():
            pc = _face_points(V, F, cm)
            dc = cKDTree(pc).query(X)[0]
            C = (dc < 0.75 * cell).reshape(shape)
            kc = int(min(12, max(2, round(CRUMB_CLOSE * an["diag"] / cell))))
            crumb_zone = ndimage.binary_dilation(C, iterations=kc)
            closed = ndimage.binary_closing(np.pad(C | r, kc), iterations=kc)[kc:-kc, kc:-kc, kc:-kc]
            r = r | (closed & crumb_zone)
        # keep the residual pieces that touch the body (the fused skin's residual or the input solid); crumbs that
        # float alone are dropped (reported) so the object stays ONE piece
        glab, nl = ndimage.label(r)
        if nl > 1:
            sizes = np.bincount(glab.reshape(-1), minlength=nl + 1)
            keep_l = np.zeros(nl + 1, bool)
            if um.any() and cinfo is not None:
                keep_l[np.unique(glab[deep & r])] = True      # pieces that weld to a term
            keep_l[int(np.argmax(sizes[1:])) + 1] = True      # and the largest piece
            keep_l[0] = False
            an["residual_dropped_cells"] = an.get("residual_dropped_cells", 0) + int(sizes[1:][~keep_l[1:]].sum())
            an["residual_kept_cells"] = an.get("residual_kept_cells", 0) + int(sizes[1:][keep_l[1:]].sum())
            r = keep_l[glab]
        if not r.any():
            # no input SOLID behind this cluster (an open / non-manifold input: the inside test has nothing to say):
            # the cluster's own faces, thickened to a closed shell like the crumbs
            C = (cKDTree(_face_points(V, F, um | cm)).query(X)[0] < 0.75 * cell).reshape(shape)
            kc = int(min(12, max(2, round(CRUMB_CLOSE * an["diag"] / cell))))
            crumb_zone = ndimage.binary_dilation(C, iterations=kc)
            r = ndimage.binary_closing(np.pad(C, kc), iterations=kc)[kc:-kc, kc:-kc, kc:-kc] | C
            an["residual_shell_clusters"] = an.get("residual_shell_clusters", 0) + 1
        phi_m = ((ndimage.distance_transform_edt(r) - ndimage.distance_transform_edt(~r)) * cell).reshape(-1)
        # the mask's own signed distance, lightly smoothed (sigma 1 cell), intersected with the input's signed
        # distance below (the inside test is robust since the pseudo-normal + winding-number SolidSkin)
        field = ndimage.gaussian_filter(phi_m.reshape(shape), 1.0).reshape(-1)
        if phi_in is not None:
            # on the input's own surface the residual follows the input's signed distance (sub-cell: the level set
            # interpolates it), not the mask's cell staircase; the mask (1 cell of slack) still cuts it inside the
            # terms; crumb shells (outside the input solid by construction) keep the mask
            fin = np.where(np.isfinite(phi_in), phi_in, -np.inf)
            field = np.where(crumb_zone.reshape(-1), field, np.minimum(field + cell, fin))
        G = field.reshape(shape)
        G = np.where(np.isfinite(G), G, -cell * 10)
        lo_ = lo.copy()

        def f(x: float, y: float, z: float) -> float:
            i, j, k = (x - lo_[0]) / cell, (y - lo_[1]) / cell, (z - lo_[2]) / cell
            i0, j0, k0 = int(math.floor(i)), int(math.floor(j)), int(math.floor(k))
            if i0 < 0 or j0 < 0 or k0 < 0 or i0 >= shape[0] - 1 or j0 >= shape[1] - 1 or k0 >= shape[2] - 1:
                return -cell
            a, b, c = i - i0, j - j0, k - k0
            g = G[i0:i0 + 2, j0:j0 + 2, k0:k0 + 2]
            g = g[0] * (1 - a) + g[1] * a
            g = g[0] * (1 - b) + g[1] * b
            return float(g[0] * (1 - c) + g[1] * c)

        man = m3d.Manifold.level_set(f, [*(lo + cell), *(hi - cell)], cell)
        # keep the pieces that weld to a term (exact intersection volume > 0) and the largest piece
        tu = _terms_union_manifold(an)
        parts_ = sorted(man.decompose(), key=lambda p: -p.volume())
        if not parts_:
            if log:
                log(f"residual cluster {cid}: empty level set (nothing kept)")
            an["residual_empty_clusters"] = an.get("residual_empty_clusters", 0) + 1
            continue
        vmax = parts_[0].volume()
        kept = [p for i, p in enumerate(parts_) if i == 0 or (
            p.volume() >= RESIDUAL_MIN_PIECE * vmax and tu is not None and (p ^ tu).volume() > 0)]
        an["residual_dropped_volume"] = an.get("residual_dropped_volume", 0.0) + float(
            sum(p.volume() for p in parts_) - sum(p.volume() for p in kept))
        man = m3d.Manifold.batch_boolean(kept, m3d.OpType.Add) if len(kept) > 1 else kept[0]
        mm_ = man.to_mesh()
        Vp = np.asarray(mm_.vert_properties, float)[:, :3]
        Fp = np.asarray(mm_.tri_verts, np.int64)
        if log:
            log(f"residual cluster {cid}: grid {tuple(shape)} cell {cell:.4g}: {len(Fp)} tris")
        if len(Fp):
            # budget weight: the input area this cluster stands for (unexplained skin + crumbs)
            pieces.append((Vp, Fp, float(an["fa"][um | cm].sum())))
    return pieces or None


# ---------------------------------------------------------------- join

def _manifold(V: np.ndarray, F: np.ndarray):
    import manifold3d as m3d
    m = m3d.Manifold(m3d.Mesh(vert_properties=np.asarray(V, np.float32), tri_verts=np.asarray(F, np.uint32)))
    if m.status() != m3d.Error.NoError or m.is_empty():
        raise ValueError(f"not a manifold solid: {m.status()}")
    return m


# Welds (FYM-FIX339). Every term and every cooked residual is a fit within a tolerance, so two of them that are one body
# in the input can miss each other (or only touch), and the exact union keeps them apart. A weld is one convex solid
# across such a gap. Every weld satisfies, and `_Welder.add` is the only way a weld gets into the output:
#   (a) it has points from both pieces it joins (`_both_sides`);
#   (b) a point pushed into a piece stays inside that piece: it goes at most half the way to where its own ray leaves the
#       piece (`_exit_depth`; exact, no tolerance of the model in it);
#   (c) at most WELD_AIR_SHARE of its volume lies outside the input (`_air_share`). This is the ONLY rule about air: a
#       hole of the input across the joint can be filled while it is under that share of the weld around it; a larger one
#       stays open (the weld is split around it, or not made). The share is measured on WELD_AIR_SAMPLES points: its
#       standard error at the limit is 0.3 % of the volume;
#   (d) it joins exactly the two pieces it was built for, read off the union itself (`_joins`): the solid overlaps both,
#       and the union with it has one body less (as many, when an earlier weld of the same pair joined them). Pieces
#       count as joined only after that.

def _inside_segments(inside, P: np.ndarray, Q: np.ndarray) -> np.ndarray:
    """Per pair (P[i], Q[i]): True when every sample strictly between the two points lies inside the input solid."""
    t = (np.arange(WELD_SEG_SAMPLES) + 1.0) / (WELD_SEG_SAMPLES + 1.0)
    X = P[:, None, :] + t[None, :, None] * (Q - P)[:, None, :]
    return inside(X.reshape(-1, 3)).reshape(len(P), WELD_SEG_SAMPLES).all(1)


def _exit_depth(P: np.ndarray, d: np.ndarray, V: np.ndarray, F: np.ndarray) -> float:
    """How far the ray P + t d, from a surface point into the solid (V, F), runs before it leaves the solid
    (Moller-Trumbore): the local thickness. Only triangles crossed from inside to outside count, so the triangle P lies
    on needs no minimum distance, however thin the solid. No such triangle (a ray along a face): 0."""
    a, e1, e2 = V[F[:, 0]], V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]
    h = np.cross(d, e2)
    det = np.einsum("ij,ij->i", e1, h)          # = -d . (e1 x e2): negative where the ray leaves
    ok = det < 0.0
    a, e1, e2, h, det = a[ok], e1[ok], e2[ok], h[ok], det[ok]
    s = P - a
    u = np.einsum("ij,ij->i", s, h) / det
    q = np.cross(s, e1)
    v = q @ d / det
    t = np.einsum("ij,ij->i", e2, q) / det
    hit = (u >= -1e-9) & (v >= -1e-9) & (u + v <= 1.0 + 1e-9) & (t >= 0.0)
    return float(t[hit].min()) if hit.any() else 0.0


def _air_share(solid, inside) -> float:
    """The share of a convex solid's volume that lies outside the input (uniform points in its fan of tetrahedra)."""
    mm = solid.to_mesh()
    V = np.asarray(mm.vert_properties, float)[:, :3]
    tet = V[np.asarray(mm.tri_verts, np.int64)]
    c = V.mean(0)
    vol = np.abs(np.linalg.det(tet - c))
    rng = np.random.default_rng(0)
    k = rng.choice(len(tet), WELD_AIR_SAMPLES, p=vol / vol.sum())
    w = rng.exponential(size=(WELD_AIR_SAMPLES, 4))
    w /= w.sum(1, keepdims=True)
    X = w[:, :1] * c + np.einsum("ij,ijk->ik", w[:, 1:], tet[k])
    return float(1.0 - np.mean(inside(X)))


def _both_sides(by_side: list) -> bool:
    """Invariant (a): points of both pieces, and enough for a solid."""
    return all(len(s) for s in by_side) and sum(len(s) for s in by_side) >= 4


def _hull_solid(X: np.ndarray, first_id: int):
    """The convex hull of the points as a union operand: float32 vertices, face ids from `first_id` on. None when
    nothing solid is left of it in float32 (a flattened hull still has status NoError and is not empty: the volume)."""
    import manifold3d as m3d
    mm = m3d.Manifold.hull_points(np.asarray(X, float)).to_mesh()
    n = len(mm.tri_verts)
    if n == 0:
        return None
    m = m3d.Manifold(m3d.Mesh(vert_properties=mm.vert_properties, tri_verts=mm.tri_verts,
                              face_id=(first_id + np.arange(n)).astype(np.uint32)))
    return m if m.status() == m3d.Error.NoError and not m.is_empty() and m.volume() > 0.0 else None


def _joins(solid, a, b, bodies_before: int, bodies_after: int, joined: bool) -> bool:
    """Invariant (d): the solid overlaps both pieces, and nothing else changed in the union's number of bodies."""
    return ((solid ^ a).volume() > 0.0 and (solid ^ b).volume() > 0.0
            and bodies_after == bodies_before - (0 if joined else 1))


class _Welder:
    """The union that the welds are added to. `add` checks the invariants (a), (c) and (d) on the solid that goes in."""

    def __init__(self, u, inside, first_id: int):
        self.u, self.inside, self.next_id = u, inside, first_id
        self.pieces = u.decompose()
        self.bodies = len(self.pieces)
        self.group = list(range(self.bodies))      # pieces with one number are one body of self.u
        self.welds: list = []

    def add(self, i: int, j: int, by_side: list) -> bool:
        if not _both_sides(by_side):
            return False
        solid = _hull_solid(np.vstack(by_side), self.next_id)
        if solid is None or _air_share(solid, self.inside) > WELD_AIR_SHARE:
            return False
        u = self.u + solid
        bodies = len(u.decompose())
        if not _joins(solid, self.pieces[i], self.pieces[j], self.bodies, bodies, self.group[i] == self.group[j]):
            return False
        self.u, self.bodies = u, bodies
        self.next_id += solid.num_tri()
        self.welds.append(solid)
        a, b = self.group[i], self.group[j]
        self.group = [a if x == b else x for x in self.group]
        return True


def _weld_cluster(welder: _Welder, i: int, j: int, sides: list, diag: float, splits: int = 0) -> None:
    """Weld the pieces i and j at one cluster of near points; `sides` = per piece (P, outward normals n, partner Q,
    gap d, (V, F) of that piece). Where the welder takes no solid for the cluster, its two halves are tried."""
    P0, n0, Q0, d0, _ = sides[0]
    c = int(np.argmin(d0))
    axis = Q0[c] - P0[c] if d0[c] > 1e-9 * diag else n0[c]
    axis = axis / np.linalg.norm(axis)
    u = np.cross(axis, np.eye(3)[int(np.argmin(np.abs(axis)))])
    u /= np.linalg.norm(u)
    v = np.cross(axis, u)
    ang = 2.0 * np.pi * np.arange(WELD_DIRS) / WELD_DIRS
    dirs = np.cos(ang)[:, None] * u + np.sin(ang)[:, None] * v
    depth = float(np.clip(min(s[3].min() for s in sides), 1e-4 * diag, 1e-2 * diag))
    by_side = []
    for P, n, _, d, (V, F) in sides:
        ks = np.unique(np.append(np.argmax(P @ dirs.T, axis=0), np.argmin(d)))
        X = np.array([P[k] - min(depth, 0.5 * _exit_depth(P[k], -n[k], V, F)) * n[k] for k in ks])
        by_side.append(X[welder.inside(X)])
    if welder.add(i, j, by_side) or splits >= WELD_SPLITS:
        return
    M = [0.5 * (s[0] + s[2]) for s in sides]
    allm = np.vstack(M)
    ax = int(np.argmax(np.ptp(allm, axis=0)))
    mid = 0.5 * (allm[:, ax].min() + allm[:, ax].max())
    for low in (True, False):
        half = [(P[sel], n[sel], Q[sel], d[sel], mesh) for (P, n, Q, d, mesh), m in zip(sides, M)
                if (sel := (m[:, ax] <= mid) == low).any()]
        if len(half) == 2:
            _weld_cluster(welder, i, j, half, diag, splits + 1)


def _near_clusters(si: tuple, sj: tuple, inside, tol_at, tol_max: float, diag: float) -> tuple[float, list]:
    """Where two pieces (P, n, tree, mesh) nearly meet through the input: the smallest such gap and, per connected
    cluster of near points, the two `sides` of `_weld_cluster`. The tolerance is taken at the middle of each gap (a face
    of a piece may lie outside every component's skin where the gap itself does not); `tol_max` only bounds the search."""
    cand, gap = [], np.inf
    for a, b in ((si, sj), (sj, si)):
        d, k = b[2].query(a[0], distance_upper_bound=2.0 * ABSORB_K * tol_max * (1.0 + 1e-12))
        near = np.nonzero(np.isfinite(d))[0]
        near = near[np.argsort(d[near], kind="stable")]
        P, Q, d = a[0][near], b[0][k[near]], d[near]
        t = tol_at(0.5 * (P + Q))
        ok = d <= 2.0 * ABSORB_K * t
        cand.append((P[ok], a[1][near][ok], Q[ok], d[ok], t[ok], a[3]))
        P, Q, d = P[ok], Q[ok], d[ok]
        at, step = 0, 256
        while at < len(d) and d[at] < gap:          # nearest first, until one lies inside the input
            hit = _inside_segments(inside, P[at:at + step], Q[at:at + step])
            if hit.any():
                gap = min(gap, float(d[at + int(np.argmax(hit))]))
                break
            at, step = at + step, 2 * step
    sides = []
    for P, n, Q, d, t, mesh in cand:
        near = np.nonzero(d <= gap + t)[0] if np.isfinite(gap) else np.zeros(0, np.int64)
        near = near[_inside_segments(inside, P[near], Q[near])]
        if not len(near):
            return np.inf, []
        sides.append((P[near], n[near], Q[near], d[near], mesh))
    M = np.vstack([0.5 * (s[0] + s[2]) for s in sides])
    # linked by cells of a quarter of that distance, not point by point (dense surfaces give 1e7 links and more)
    cells, at = np.unique(np.floor((M - M.min(0)) / (0.25 * WELD_CLUSTER * diag)).astype(np.int64), axis=0,
                          return_inverse=True)
    link = cKDTree(cells).query_pairs(4.0, output_type="ndarray")
    n, lab = connected_components(coo_matrix((np.ones(len(link)), (link[:, 0], link[:, 1])),
                                             shape=(len(cells), len(cells))), directed=False)
    lab = lab[at.reshape(-1)]
    labs = np.split(lab, [len(sides[0][0])])
    clusters = [[tuple(x[l == c] for x in s[:4]) + (s[4],) for s, l in zip(sides, labs) if (l == c).any()]
                for c in range(n)]
    return gap, [c for c in clusters if len(c) == 2]


def _weld_solids(u, inside, tol, tol_max: float | None = None, first_id: int = 0) -> tuple[Any, list]:
    """Weld the pieces of the union `u` that nearly meet through the input (`inside`), nearest pair first; the invariants
    are stated above. Reach: a gap up to ABSORB_K x tol per side (the farthest a skin face may lie from the term that
    explains it). `tol`: a number, or points -> tolerance per point (that of the component the point lies in) with its
    upper bound `tol_max`. Returns the welded union and the weld solids (face ids from `first_id` on)."""
    welder = _Welder(u, inside, first_id)
    pieces = welder.pieces
    if len(pieces) < 2:
        return u, []
    if callable(tol):
        if tol_max is None:
            raise ValueError("a tolerance per point needs its upper bound tol_max")
        tol_at = tol
    else:
        tol_max, tol_at = float(tol), lambda Q: np.full(len(Q), float(tol))
    # the model's size, from the pieces that stay in any case: a crumb far out in the air, dropped after the welds,
    # must not coarsen them; a small piece that a weld will keep lies within reach of these, so it adds next to nothing
    area = np.array([p.surface_area() for p in pieces])
    big = [p.bounding_box() for p, s in zip(pieces, area) if s >= min(FLOAT_DROP_SHARE * area.sum(), area.max())]
    diag = float(np.linalg.norm(np.max([b[3:] for b in big], axis=0) - np.min([b[:3] for b in big], axis=0)))
    surf = []       # per piece: dense surface points, their face normals, a tree; its own triangles
    for p in pieces:
        mm = p.to_mesh()
        mesh = (np.asarray(mm.vert_properties, float)[:, :3], np.asarray(mm.tri_verts, np.int64))
        V, F = T.subdivide_long(*mesh, diag / 128.0)
        n = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
        n /= np.maximum(np.linalg.norm(n, axis=1), 1e-30)[:, None]
        P = V[F].mean(1)
        surf.append((P, n, cKDTree(P), mesh))
    pairs = []
    for i in range(len(pieces)):
        for j in range(i + 1, len(pieces)):
            gap, clusters = _near_clusters(surf[i], surf[j], inside, tol_at, tol_max, diag)
            if clusters:
                pairs.append((gap, i, j, clusters))
    pairs.sort(key=lambda x: x[:3])
    # a weld that would also run into a third piece is refused (d); it can become possible once that piece is joined
    # to one of the two, so the pairs left over are tried again as long as something was joined (at most once a piece)
    for _ in pieces:
        before = welder.bodies
        for _, i, j, clusters in pairs:
            if welder.group[i] != welder.group[j]:
                for sides in clusters:
                    _weld_cluster(welder, i, j, sides, diag)
        if welder.bodies == before:
            break
    return welder.u, welder.welds


def _weld_args(an: dict[str, Any]) -> dict | None:
    """The input solid and the ownership tolerance for exact_union's welds (None without an input skin). The tolerance
    at a point is that of the component whose skin holds the point (its solid terms' largest; no term: 0)."""
    comps = [(c["skin"], max((float(an["terms"][k].get("own_tol", 0.0)) for k in c["terms"]
                             if _solid(an["terms"][k])), default=0.0))
             for c in an["comps"] if "skin" in c]

    def inside(Q: np.ndarray) -> np.ndarray:
        r = np.zeros(len(Q), bool)
        for sk, _ in comps:
            r |= sk.query(Q)[1] < 0
        return r

    def tol(Q: np.ndarray) -> np.ndarray:
        r = np.zeros(len(Q))
        for sk, t in comps:
            r = np.where(sk.query(Q)[1] < 0, np.maximum(r, t), r)
        return r

    return {"inside": inside, "tol": tol, "tol_max": max(t for _, t in comps)} if comps else None


def exact_union(parts: list, drop: dict | None = None, weld: dict | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact union (manifold3d). A part is (V, F) or (V, F, face_id): triangles sharing a face id are one source
    polygon (a term's quad); manifold3d carries the ids through the boolean, so the quads that the union did not cut
    come back whole (`quads_from_ids`). Returns V, F, face id per output triangle (parts without ids get one id per
    triangle). With `weld` = {"inside": points -> bool array of the input solid, "tol": ownership tolerance (a number,
    or points -> one per point, with its upper bound in "tol_max")}: pieces that miss each other across a gap the input fills are welded (`_weld_solids`;
    the number of weld solids is left in weld["solids"]). Then, with `drop` (a dict for the report): pieces of the
    result under FLOAT_DROP_SHARE of the surface area that float free of the main piece are dropped and counted there
    (after the welds: a small piece that a weld attaches does not float)."""
    import manifold3d as m3d
    ms = []
    off = 1 + max((int(np.max(p[2])) for p in parts if len(p) > 2 and len(p[2])), default=-1)
    for p in parts:
        V, F = p[0], np.asarray(p[1], np.int64)
        if len(p) > 2:      # given ids are global (the caller keeps them unique)
            fid = np.asarray(p[2], np.int64)
        else:
            fid = off + np.arange(len(F))
            off += len(F)
        m = m3d.Manifold(m3d.Mesh(vert_properties=np.asarray(V, np.float32), tri_verts=np.asarray(F, np.uint32),
                                  face_id=fid.astype(np.uint32)))
        if m.status() != m3d.Error.NoError or m.is_empty():
            raise ValueError(f"not a manifold solid: {m.status()}")
        ms.append(m)
    u = m3d.Manifold.batch_boolean(ms, m3d.OpType.Add) if len(ms) > 1 else ms[0]
    if weld is not None:
        u, welds = _weld_solids(u, weld["inside"], weld["tol"], weld.get("tol_max"), off)
        weld["solids"] = len(welds)
    if drop is not None:
        ps = u.decompose()
        if len(ps) > 1:
            tot = sum(p.surface_area() for p in ps)
            keep = [p for p in ps if p.surface_area() >= FLOAT_DROP_SHARE * tot]
            if not keep:
                keep = [max(ps, key=lambda p: p.surface_area())]
            drop["pieces"] = len(ps) - len(keep)
            drop["area_share"] = round(1.0 - sum(p.surface_area() for p in keep) / tot, 5)
            u = m3d.Manifold.batch_boolean(keep, m3d.OpType.Add) if len(keep) > 1 else keep[0]
    mm = u.to_mesh()
    return (np.asarray(mm.vert_properties, float)[:, :3], np.asarray(mm.tri_verts, np.int64),
            np.asarray(mm.face_id, np.int64))


QUAD_PAIR_MAX_DEG = 2.0     # two triangles become one quad when their normals differ by < this and the quad is convex
QUAD_PAIR_MIN_ANGLE = 30.0  # ... with no corner under this (no slivers)


def _quad_ok(V: np.ndarray, quad: list[int], nrm: np.ndarray) -> float:
    """Worst corner (min(angle, 180 - angle), degrees) of a convex quad; -1 when not convex."""
    P = V[quad]
    worst = 180.0
    for k in range(4):
        d1, d2 = P[k - 1] - P[k], P[(k + 1) % 4] - P[k]
        if float(np.cross(d2, d1) @ nrm) <= 0:
            return -1.0
        ang = math.degrees(math.acos(max(-1.0, min(1.0, float(d1 @ d2) / max(np.linalg.norm(d1) * np.linalg.norm(d2), 1e-30)))))
        worst = min(worst, ang, 180.0 - ang)
    return worst


def _pairs(V: np.ndarray, F: np.ndarray, allowed=None, min_angle: float = QUAD_PAIR_MIN_ANGLE,
           max_deg: float = QUAD_PAIR_MAX_DEG) -> list[tuple]:
    """Greedy best-first matching of adjacent near-coplanar triangle pairs into convex quads: [(a, b, quad)].
    `allowed(a, b)` restricts the pairs (source face ids)."""
    n = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    n /= np.maximum(np.linalg.norm(n, axis=1), 1e-30)[:, None]
    E = np.vstack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    fid = np.tile(np.arange(len(F)), 3)
    key = np.sort(E, axis=1)
    o = np.lexsort((key[:, 1], key[:, 0]))
    ks, fs, es = key[o], fid[o], E[o]
    same = np.all(ks[1:] == ks[:-1], axis=1)
    cands = []
    cos_max = math.cos(math.radians(max_deg))
    for i in np.nonzero(same)[0]:   # bounded by the edge count
        a, b = int(fs[i]), int(fs[i + 1])
        if a == b or float(n[a] @ n[b]) < cos_max or (allowed is not None and not allowed(a, b)):
            continue
        u, v = int(es[i][0]), int(es[i][1])      # directed edge u->v in face a
        pa = [x for x in F[a] if x not in (u, v)]
        pb = [x for x in F[b] if x not in (u, v)]
        if len(pa) != 1 or len(pb) != 1:
            continue
        quad = [u, pb[0], v, pa[0]]               # a = (u, v, pa) ccw -> quad u, pb, v, pa keeps the winding
        worst = _quad_ok(V, quad, n[a])
        if worst >= min_angle:
            cands.append((-worst, a, b, quad))
    cands.sort(key=lambda x: x[0])
    used = np.zeros(len(F), bool)
    out = []
    for _, a, b, quad in cands:
        if used[a] or used[b]:
            continue
        used[a] = used[b] = True
        out.append((a, b, [int(x) for x in quad]))
    return out


FLIP_COPLANAR_REL = 1e-7    # two triangles are coplanar when the tetra volume <= this x (edge length)^3 ...
FLIP_MAX_PER_TRI = 20        # bound on flips


def planar_delaunay_flips(V: np.ndarray, F: np.ndarray, fid: np.ndarray | None = None,
                          keep_ids=None) -> tuple[np.ndarray, int]:
    """FYM-FS8 step 2: Lawson's edge flips (Lawson 1977; the Delaunay criterion: flip the shared edge when the two
    opposite angles sum to more than pi) between COPLANAR triangle pairs only, so the surface, its vertices and its
    boundary stay exactly as they are (no T-junction, same geometry): the sliver fans the exact union leaves in a cut
    planar cell become the max-min-angle triangulation of the same points. Triangles of a source quad that came back
    whole (`keep_ids`) are not touched. Bounded by FLIP_MAX_PER_TRI x the triangle count. Returns F, flips."""
    V = np.asarray(V, float)
    F = np.asarray(F, np.int64).copy()
    keep = np.zeros(len(F), bool)
    if fid is not None and keep_ids:
        ids, cnt = np.unique(fid, return_counts=True)
        two = set(ids[cnt == 2].tolist()) & set(int(x) for x in keep_ids)
        keep = np.isin(fid, list(two)) if two else keep
    emap: dict[tuple[int, int], list[int]] = {}

    def add(t):
        for k in range(3):
            a, b = int(F[t, k]), int(F[t, (k + 1) % 3])
            emap.setdefault((a, b) if a < b else (b, a), []).append(t)

    def rem(t):
        for k in range(3):
            a, b = int(F[t, k]), int(F[t, (k + 1) % 3])
            lst = emap.get((a, b) if a < b else (b, a))
            if lst and t in lst:
                lst.remove(t)

    for t in range(len(F)):
        add(t)
    queue = list(emap.keys())
    flips = 0
    limit = FLIP_MAX_PER_TRI * len(F)
    steps = 0
    while queue and steps < limit:      # bounded
        steps += 1
        e = queue.pop()
        lst = emap.get(e)
        if not lst or len(lst) != 2:
            continue
        t1, t2 = lst
        if keep[t1] or keep[t2]:
            continue
        a, b = e
        f1, f2 = F[t1].tolist(), F[t2].tolist()
        # orient so that t1 = (a, b, c) and t2 = (b, a, d)
        i1 = f1.index(a)
        if f1[(i1 + 1) % 3] != b:
            a, b = b, a
            i1 = f1.index(a)
        if f1[(i1 + 1) % 3] != b:
            continue
        c = f1[(i1 + 2) % 3]
        i2 = f2.index(b)
        if f2[(i2 + 1) % 3] != a:
            continue
        d = f2[(i2 + 2) % 3]
        if c == d or ((c, d) if c < d else (d, c)) in emap and emap[(c, d) if c < d else (d, c)]:
            continue
        A, B, C, D = V[a], V[b], V[c], V[d]
        L = max(np.linalg.norm(B - A), np.linalg.norm(C - A), np.linalg.norm(D - A), 1e-30)
        if abs(float(np.dot(np.cross(B - A, C - A), D - A))) > FLIP_COPLANAR_REL * L ** 3:
            continue
        n = np.cross(B - A, C - A) + np.cross(A - B, D - B)
        if np.linalg.norm(n) < 1e-30:
            continue
        # quad a, d, b, c must be strictly convex for the flip
        P = [A, D, B, C]
        if any(float(np.dot(np.cross(P[(k + 1) % 4] - P[k], P[(k + 2) % 4] - P[(k + 1) % 4]), n)) <= 1e-14 * L * L
               for k in range(4)):
            continue

        def ang(p, q, r):
            u, v = q - p, r - p
            return math.atan2(float(np.linalg.norm(np.cross(u, v))), float(np.dot(u, v)))
        if ang(C, A, B) + ang(D, B, A) <= math.pi + 1e-9:
            continue
        rem(t1)
        rem(t2)
        F[t1] = [a, d, c]
        F[t2] = [d, b, c]
        add(t1)
        add(t2)
        flips += 1
        for x, y in ((a, d), (d, b), (b, c), (c, a)):
            queue.append((x, y) if x < y else (y, x))
    return F, flips


def pair_quads(V: np.ndarray, F: np.ndarray, fid: np.ndarray | None = None, quad_ids=None,
               force_ids=None) -> list[list[int]]:
    """Triangles -> quad-dominant polygons. With source face ids (`fid`, `quad_ids` = the ids that were quads): first
    every source quad the union left whole (its two triangles, nothing else, under that id) comes back as that quad;
    then the remaining triangles are paired when (near) coplanar, convex and with no corner under
    QUAD_PAIR_MIN_ANGLE, best pairs first (greedy matching, the 'tris to quads' join of Blender's editor). Same
    surface, same vertices; triangles that find no partner stay triangles. `force_ids` (FYM-FS8: the face patch's
    curved quads): source quads restored with no planarity / convexity check."""
    V = np.asarray(V, float)
    F = np.asarray(F, np.int64)
    if len(F) == 0:
        return []
    used = np.zeros(len(F), bool)
    out = []
    if fid is not None and quad_ids is not None:
        ids, cnt = np.unique(fid, return_counts=True)
        two = set(ids[cnt == 2].tolist()) & set(int(x) for x in quad_ids)
        if force_ids:
            fset = two & set(int(x) for x in force_ids)
            for a, b, quad in _pairs(V, F, lambda a, b: fid[a] == fid[b] and int(fid[a]) in fset, min_angle=-1e9,
                                     max_deg=180.0):
                used[a] = used[b] = True
                out.append(quad)
        for a, b, quad in _pairs(V, F, lambda a, b: not used[a] and not used[b] and fid[a] == fid[b]
                                 and int(fid[a]) in two, min_angle=1.0):
            used[a] = used[b] = True
            out.append(quad)
    rest = np.nonzero(~used)[0]
    for a, b, quad in _pairs(V, F[rest]):
        used[rest[a]] = used[rest[b]] = True
        out.append(quad)
    out += [[int(x) for x in F[i]] for i in np.nonzero(~used)[0]]
    return out


def term_face_ids(V: np.ndarray, F: np.ndarray) -> tuple[np.ndarray, list[int]]:
    """Face ids for a term's triangles: each quad of the emission (paired as above) one id, each lone triangle its
    own; returns (ids, the ids that are quads)."""
    fid = np.arange(len(F), dtype=np.int64)
    q = []
    for a, b, _ in _pairs(np.asarray(V, float), np.asarray(F, np.int64)):
        fid[b] = fid[a]
        q.append(int(fid[a]))
    return fid, q


def _save_poly_obj(path: Path, V: np.ndarray, P: list[list[int]]) -> None:
    with open(path, "w") as f:
        f.write("".join(f"v {x:.9g} {y:.9g} {z:.9g}\n" for x, y, z in V))
        f.write("".join("f " + " ".join(str(i + 1) for i in p) + "\n" for p in P))


def mesh_facts(V: np.ndarray, F: np.ndarray) -> dict[str, int]:
    from fym_io import exact_weld_vf, mesh_components
    if len(F) == 0:
        return {"components": 0, "boundary_edges": 0, "nonmanifold_edges": 0}
    Vw, Fw = exact_weld_vf(np.asarray(V, float), np.asarray(F, np.int64))
    E = np.sort(np.vstack([Fw[:, [0, 1]], Fw[:, [1, 2]], Fw[:, [2, 0]]]), axis=1)
    _, cnt = np.unique(E, axis=0, return_counts=True)
    return {"components": int(mesh_components(Vw, Fw)[0]), "boundary_edges": int((cnt == 1).sum()),
            "nonmanifold_edges": int((cnt > 2).sum())}


def _cook_residual(res: list, n_res: int, work: Path, tag: str, cli: Path | None, timeout_s: int):
    """Every residual cluster cooked by `fymesher voxel --faces` at its area share of n_res (the cook of the secant
    below); (V, F) of all clusters or None on a failed cook."""
    from fym_io import CLI_WRITTEN, _run_fymesher, load_any_mesh
    wsum = sum(p[2] for p in res)
    Vs, Fs, off = [], [], 0
    for k, (_, _, wk) in enumerate(res):
        nk = max(16, int(round(n_res * wk / max(wsum, 1e-30))))
        ro = work / f"residual_{tag}_{k}_{nk}.obj"
        rc, _, _ = _run_fymesher(cli, ["voxel", str(work / f"residual_solid_{k}.obj"), "-o", str(ro), "--faces",
                                       str(nk)], timeout_s)
        if rc not in CLI_WRITTEN or not ro.is_file():
            return None
        Vk, Fk = load_any_mesh(ro, weld=True)
        Vs.append(Vk)
        Fs.append(Fk + off)
        off += len(Vk)
    return np.vstack(Vs), np.vstack(Fs)


def need_allocation(an: dict[str, Any], budget: int, lvl0, res, placed, work: Path, name: str, cli, timeout_s: int,
                    log=None) -> dict[str, Any]:
    """FYM-FS9 step 3: the level budget split by NEED over the parts (scene_head.py module doc): error-vs-triangles
    options per solid term (curved terms by resolution, boxes by bevel segments on their coarsest lattice), the head by
    its cage ladder, the voxel residual by two trial cooks; ONE common error level for (1 - SEAM_RESERVE) x budget.
    The head is PLANES when its smallest cage does not fit next to the other parts' cheapest options."""
    import scene_head as SH
    fam = T.families()
    parts: list[dict[str, Any]] = []
    res_of: dict[str, dict[int, float]] = {}
    seg_of: dict[str, dict[int, int]] = {}
    for t in an["terms"]:
        if t["family"] == "template":
            continue
        tid = str(t["id"])
        if t["family"] == "box":
            if GRID_BOXES and budget >= GRID_MIN_BUDGET:
                opts, so = SH.box_options(t["params"])
                seg_of[tid] = so
            else:
                em = fam["box"].emit(t["params"], lvl0)
                opts = [(int(len(em.F)), 0.0)]
        else:
            opts, ro = SH.term_options(fam[t["family"]], t["params"], lvl0.resolution, T)
            opts = [(n, e) for n, e in opts if n <= budget] or opts[:1]
            res_of[tid] = ro
        parts.append({"name": tid, "family": t["family"], "options": SH.monotone(opts)})
    if placed:
        parts.append({"name": "head", "family": "template (cage ladder)",
                      "options": SH.monotone([(p["tris"], p["err"]) for p in placed])})
    trials = []
    if res:
        for k, (Vp, Fp, _) in enumerate(res):
            _save_obj(work / f"residual_solid_{k}.obj", Vp, Fp)
        Vs = np.vstack([p[0] for p in res])
        Fs = np.vstack([p[1] + sum(len(q[0]) for q in res[:i]) for i, p in enumerate(res)])
        for fr in SH.RESIDUAL_TRIAL:
            n_t = max(16, int(round(fr * budget)))
            ck = _cook_residual(res, n_t, work, f"trial_{name}", cli, timeout_s)
            if ck is not None:
                trials.append((int(len(ck[1])), SH.emission_error(ck[0], ck[1], Vs, Fs)))
        parts.append({"name": "residual", "family": "voxel residual", "curve": SH.residual_curve(trials, budget),
                      "trials": trials})
    b_eff = (1.0 - SH.SEAM_RESERVE) * budget
    sol = SH.allocate_common_error(parts, b_eff)
    planes_why = None
    if placed:
        cheapest = sum((p["options"][0][0] if "options" in p else p["curve"][2]) for p in parts)
        if cheapest > b_eff or sol["alloc"]["head"][0] < 2 * SH.PLANES_MIN_QUADS:
            planes_why = (f"the smallest cage ({placed[0]['tris']} tris) does not fit next to the other parts' "
                          f"cheapest options ({int(cheapest)} > {int(b_eff)})")
            parts = [p for p in parts if p["name"] != "head"]
            sol = SH.allocate_common_error(parts, b_eff)
    out: dict[str, Any] = {"res": {}, "box": {}, "head_cage": None}
    for p in parts:
        n, e = sol["alloc"][p["name"]]
        if p["name"] in res_of:
            out["res"][p["name"]] = res_of[p["name"]][int(n)]
        if p["name"] in seg_of:
            out["box"][p["name"]] = (int(n), seg_of[p["name"]][int(n)])
        if p["name"] == "head":
            out["head_cage"] = SH.cage_for_tris(placed, n)
    diag = float(an["diag"])
    out["doc"] = {"method": "one common error level over the parts' error-vs-triangles curves (min-max LOD selection; "
                            "Funkhouser & Sequin 1993)", "budget_for_parts": int(b_eff),
                  "lambda_x_diag": round(sol["lambda"] / diag, 7),
                  "parts": {p["name"]: {"family": p["family"], "tris": int(round(sol["alloc"][p["name"]][0])),
                                        "err_x_diag": round(sol["alloc"][p["name"]][1] / diag, 7),
                                        "options": [(int(n), round(e / diag, 7)) for n, e in p.get("options", [])],
                                        **({"trials": [(n, round(e / diag, 7)) for n, e in p["trials"]]}
                                           if "trials" in p else {})}
                            for p in parts},
                  "head_planes_why": planes_why}
    if log:
        log(f"need budget {budget}: " + ", ".join(f"{k} {v['tris']}" for k, v in out["doc"]["parts"].items()))
    return out


def need_box_grid(t: dict[str, Any], alloc: dict[str, Any], coarsen: float = 1.0):
    """FYM-FS9: a box at its allocated segment count on its coarsest lattice (scene_head.box_options)."""
    import scene_boxgrid as BG
    tid = str(t["id"])
    if tid not in alloc["box"]:
        return None
    n, k = alloc["box"][tid]
    p = t["params"]
    half = np.asarray(p["half"], float)
    V, Q, info = BG.grid_box(p["c"], p["R"], p["half"], int(p.get("bevel_axis", 2)), float(p.get("bevel_v", 0.0)),
                             float(2.0 * half.max()), k)
    nq = len(Q)
    F = np.empty((2 * nq, 3), np.int64)
    F[0::2] = Q[:, [0, 1, 2]]
    F[1::2] = Q[:, [0, 2, 3]]
    info = {**info, "need_tris": int(n), "segments": int(k)}
    return V, F, np.repeat(np.arange(nq, dtype=np.int64), 2), list(range(nq)), info


def emit_scene_level(an: dict[str, Any], budget: int | None, out_dir: Path, name: str, cli: Path | None,
                     timeout_s: int, log=None) -> dict[str, Any]:
    from fym_io import CLI_WRITTEN, _run_fymesher, load_any_mesh
    fam = T.families()
    work = out_dir / "work"
    work.mkdir(parents=True, exist_ok=True)
    lvl0 = T.Level.for_budget(budget, an["area"], an["diag"], name)
    try:
        import manifold3d  # noqa: F401
        have_m3d = True
    except ImportError:
        have_m3d = False
    has_res = bool((an["owner"] < 0).any()) or not all(_solid(t) for t in an["terms"])
    doc: dict[str, Any] = {"level": name, "budget": "min" if budget is None else int(budget),
                           "resolution": lvl0.resolution}
    # the residual solid is built at the level's resolution (RESIDUAL_CELL_RES x resolution): detail under the level
    # (crumb tunnels, thin scraps) is dropped before the cook, the same level rule the terms follow
    h_ref = min((c["h"] for c in an["comps"]), default=an["diag"] / 256)
    cell_min = max(h_ref, RESIDUAL_CELL_RES * lvl0.resolution) if budget is not None else h_ref
    # FYM-FS9 step 2: the recognised human head as a closed cage of the ladder (scene_head.py); which cage (or planes)
    # is decided by the need-based allocation below, so the residual is first built with the head drawn
    import scene_head as SH
    head_t = next((t for t in an["terms"] if SH.is_head_term(t)), None) if (SH.HEAD_CAGE and have_m3d) else None
    placed = SH.head_cages(an, head_t, log) if head_t is not None else None
    if head_t is not None and not placed:
        head_t = None

    def set_head(drawn: dict[str, Any] | None) -> None:
        """Mark the head term as drawn (a solid cage) or not at this level; the term-union caches follow."""
        if head_t is None:
            return
        head_t.pop("cage_solid", None)
        head_t.pop("cage_ref", None)
        if drawn is not None:
            head_t["cage_solid"] = True
            head_t["cage_ref"] = placed[-1]
        sk = tuple(sorted(t["id"] for t in an["terms"] if _solid(t)))
        if an.get("_solid_key") != sk:
            an.pop("term_skins", None)
            an.pop("terms_union_m", None)
            an["_solid_key"] = sk

    def residual_for() -> Any:
        cache = an.setdefault("residual_by_cell", {})
        key = (round(cell_min, 9), an.get("_solid_key"))
        if key not in cache:
            cache[key] = residual_solid(an, log, cell_min) if have_m3d else None
        return cache[key]

    set_head(placed[-1] if placed else None)
    res = residual_for()
    for k, (Vp, Fp, _) in enumerate(res or []):
        _save_obj(work / f"residual_solid_{k}.obj", Vp, Fp)
    target = budget if budget is not None else None
    # FYM-FS9 step 3: the budget by NEED (one common error level over the parts' error curves; scene_head.py)
    alloc = None
    head_cage = placed[0] if (placed and budget is None) else None
    if budget is not None and have_m3d and SH.NEED_BUDGET:
        alloc = need_allocation(an, budget, lvl0, res, placed, work, name, cli, timeout_s, log)
        head_cage = alloc.get("head_cage")
        doc["need_budget"] = alloc["doc"]
    elif placed and budget is not None:
        share_h = float(an["fa"][an["owner"] == head_t["id"]].sum() / max(an["area"], 1e-30))
        head_cage = SH.cage_for_tris(placed, min(0.3 * budget, 4.0 * share_h * budget))
    if head_t is not None:
        set_head(head_cage)
        res = residual_for()
        for k, (Vp, Fp, _) in enumerate(res or []):
            _save_obj(work / f"residual_solid_{k}.obj", Vp, Fp)
        doc["head"] = ({"drawn": "cage", "cage": head_cage["name"], "quads": head_cage["quads"],
                        "err_vs_fine_cage": round(head_cage["err"] / an["diag"], 7), "fit": head_cage.get("fit")}
                       if head_cage is not None else
                       {"drawn": "planes", "rule": f"under 2 x {SH.PLANES_MIN_QUADS} triangles for the head"})
    doc["residual_cell"] = cell_min
    doc["residual_dropped_volume"] = round(float(an.get("residual_dropped_volume", 0.0)), 6)

    quad_ids: list[int] = []
    head_force: list[int] = []
    box_doc: dict[str, Any] = {}
    # FYM-FS8 step 1: a recognised face (template term) is drawn with its own loops: patch per level, stitched into
    # the union below (scene_face.py); none under scene_face.FACE_MIN_BUDGET
    face_patch = None
    face_doc: dict[str, Any] = {}
    tpl = [t for t in an["terms"] if t["family"] == "template" and not t.get("cage_solid")]
    if tpl and have_m3d:
        import scene_face as SF
        t0_ = tpl[0]
        share_t = float(an["fa"][an["owner"] == t0_["id"]].sum() / max(an["area"], 1e-30))
        fp = an.setdefault("face_patch_by_budget", {})
        if budget not in fp:
            try:
                h_b = min((c["h"] for c in an["comps"]), default=an["diag"] / 256)
                fp[budget] = SF.face_patch(t0_, budget, share_t, log, ref=(an["V"], an["F"]),
                                           buried=lambda P: _term_depth(an, P) > -SF.BURIED_H * h_b)
            except Exception as e:     # a template the reduction cannot take: the head stays residual
                fp[budget] = {"why": f"face patch failed: {e}"[:200]}
        face_patch = fp[budget] if "V" in fp[budget] else None
        face_doc = {"term": t0_["id"], "area_share": round(share_t, 4),
                    "patch": ({k: v for k, v in fp[budget].get("report", {}).items()} if fp[budget].get("report") else None),
                    "why_not": fp[budget].get("why")}
    face_tris = 2 * len(face_patch["Q"]) if face_patch is not None else 0
    face_force: list[int] = []

    def with_face(Vu, Fu, Iu):
        """The union with the face patch stitched in (FYM-FS8); the plain union when the join fails (stated)."""
        if face_patch is None:
            return Vu, Fu, Iu
        import scene_face as SF
        r = SF.stitch_face(Vu, Fu, Iu, face_patch, int(Iu.max()) + 1 if len(Iu) else 0)
        if isinstance(r, dict):
            face_doc["join"] = r
            face_doc["drawn"] = False
            return Vu, Fu, Iu
        V2, F2, I2, q2, rep = r
        face_force.clear()
        face_force.extend(q2)
        face_doc["join"] = rep
        face_doc["drawn"] = True
        return V2, F2, I2

    def draw(level: T.Level) -> list[tuple]:
        quad_ids.clear()
        out = []
        base = 0
        box_doc.clear()
        for t in filter(_solid, an["terms"]):
            g = None
            if t.get("cage_solid"):
                # FYM-FS9: the head cage, one face id per quad
                Vt, Ft, fid, q = SH.cage_part(head_cage)
                out.append((Vt, Ft, fid + base))
                quad_ids.extend(x + base for x in q)
                head_force.clear()
                head_force.extend(x + base for x in q)   # cage quads are not planar: paired by id (forced)
                base += len(Ft)
                continue
            if alloc is not None and t["family"] == "box" and GRID_BOXES and budget >= GRID_MIN_BUDGET:
                g = need_box_grid(t, alloc, level.resolution / lvl0.resolution)
            elif t["family"] == "box" and GRID_BOXES and (budget is None or budget >= GRID_MIN_BUDGET):
                # FYM-FS8 step 2: the box as an axis-aligned quad lattice (scene_boxgrid.py)
                import scene_boxgrid as BG
                from terms.primitives import CHORD_FRAC
                sh = float(an["fa"][an["owner"] == t["id"]].sum() / max(an["area"], 1e-30))
                g = BG.emit_box_grid(t["params"], level.resolution, CHORD_FRAC, budget=budget, share=sh)
            if g is not None:
                Vt, Ft, fid, q, info = g
                box_doc[str(t["id"])] = info
            else:
                lv_t = level
                if alloc is not None and str(t["id"]) in alloc["res"]:
                    # FYM-FS9: the term at its own resolution from the allocation (x the coarsening factor)
                    lv_t = T.Level(level.name, level.budget,
                                   alloc["res"][str(t["id"])] * level.resolution / lvl0.resolution)
                em = fam[t["family"]].emit(t["params"], lv_t)
                Vt, Ft = np.asarray(em.V, float), np.asarray(em.F, np.int64)
                fid, q = term_face_ids(Vt, Ft)
            out.append((Vt, Ft, fid + base))
            quad_ids.extend(x + base for x in q)
            base += len(Ft)
        return out

    if not have_m3d:
        # stated fallback: voxel union of everything
        parts = draw(lvl0)
        if has_res:
            # the same residual as residual_solid: a term draw() leaves out (open template) keeps its owned faces here
            m = (an["owner"] < 0) | np.isin(an["owner"], [t["id"] for t in an["terms"] if not _solid(t)])
            Vr, Fr, _ = _sub(an["V"], an["F"], m)
            parts.append((Vr, Fr))
        Vs, Fs, off = [], [], 0
        for Vp, Fp, *_ in parts:
            Vs.append(Vp)
            Fs.append(Fp + off)
            off += len(Vp)
        src = work / f"fallback_{name}.obj"
        _save_obj(src, np.vstack(Vs), np.vstack(Fs))
        ro = work / f"fallback_{name}.voxel.obj"
        rc, _, err = _run_fymesher(cli, ["voxel", str(src), "-o", str(ro), "--faces", str(target or 2000)], timeout_s)
        if rc not in CLI_WRITTEN or not ro.is_file():
            return {**doc, "status": "declined", "declined_why": f"fallback voxel failed rc {rc}", "obj": None}
        Vo, Fo = load_any_mesh(ro, weld=False)
        Fid = None
        join = "FALLBACK: no manifold3d: fymesher voxel of all terms + the residual (term topology lost)"
    else:
        level = lvl0
        refined = 0
        if budget is not None and alloc is None:
            # the terms take their AREA share of the budget (not just the chord rule at the level's mean edge, which
            # leaves curved terms far coarser than the voxel residual that gets the rest): refine the term
            # resolution (bounded) while their triangles stay under that share
            own = an["owner"]
            sids = [t["id"] for t in an["terms"] if _solid(t)]
            share = float(an["fa"][np.isin(own, sids)].sum() / max(an["area"], 1e-30)) if sids else 0.0
            target_t = share * budget - face_tris      # FYM-FS8: the drawn face is part of the terms' share
            for _ in range(TERM_REFINE_STEPS):   # bounded
                nxt = T.Level(name, budget, level.resolution / TERM_REFINE_FACTOR)
                if sum(len(f) for _, f, _ in draw(nxt)) > target_t:
                    break
                level = nxt
                refined += 1
            doc["term_refine_steps"] = refined
            doc["term_area_share"] = round(share, 4)
        coarsened = 0
        tries = []
        Vo = Fo = None
        join = None
        declined = None
        prev_t = None
        for step in range(COARSEN_STEPS + 1):   # bounded
            tparts = draw(level)
            t_tris = sum(len(p[1]) for p in tparts)
            if prev_t is not None and t_tris >= prev_t:
                break                           # coarsening no longer changes the terms: the same tries again
            prev_t = t_tris
            if budget is not None and t_tris + face_tris + (16 if has_res else 0) > budget and step < COARSEN_STEPS:
                coarsened += 1
                level = T.Level(name, budget, lvl0.resolution * 2 ** coarsened)
                continue
            doc["term_tris"] = int(t_tris)
            if res is None:
                try:
                    weld = _weld_args(an)
                    Vo, Fo, Fid = (exact_union(tparts, **({"weld": weld} if weld else {})) if tparts
                                   else (np.zeros((0, 3)), np.zeros((0, 3), np.int64), None))
                    doc["weld_solids"] = (weld or {}).get("solids", 0)
                except Exception as e:     # a term emission the union cannot take at this level
                    Vo = None
                    tries.append({"error": f"union of the terms: {e}"[:200]})
                    break
                join = "exact union (manifold3d), terms only" + (
                    f" (the unexplained surface gave no residual solid: {an.get('residual_empty_clusters', 0)} empty "
                    "clusters; that surface is NOT in the output)" if has_res else "")
                break
            n_res = max(16, (budget if budget is not None else 2000) - t_tris - face_tris)
            best = None
            best_face: tuple = ([], {})
            best_welds = 0
            for _ in range(BUDGET_TRIES):   # bounded secant on the residual share
                # every residual cluster is cooked by fymesher voxel at its area share of the residual budget
                wsum = sum(p[2] for p in res)
                cooked, err_s = [], None
                for k, (_, _, wk) in enumerate(res):
                    nk = max(16, int(round(n_res * wk / max(wsum, 1e-30))))
                    ro = work / f"residual_{name}_{k}_{nk}.obj"
                    if RESIDUAL_FINE_COOK and budget is not None:
                        # FYM-FS8 step 4: cook at a FINER voxel cell, then QEM to the share (fymesher voxel --cell
                        # --budgets: one surface-nets remesh at that cell, projected on the solid, decimated)
                        rdir = work / f"residual_{name}_{k}_{nk}_fine"
                        cook_cell = max(h_ref, RESIDUAL_COOK_CELL_K * cell_min)
                        rc, _, err = _run_fymesher(cli, ["voxel", str(work / f"residual_solid_{k}.obj"), "-o",
                                                         str(rdir), "--cell", f"{cook_cell:.9g}", "--budgets",
                                                         str(nk)], timeout_s)
                        got = sorted(rdir.glob("lod*.glb")) if rdir.is_dir() else []
                        ro = got[0] if got else ro
                    else:
                        rc, _, err = _run_fymesher(cli, ["voxel", str(work / f"residual_solid_{k}.obj"), "-o",
                                                         str(ro), "--faces", str(nk)], timeout_s)
                    if rc not in CLI_WRITTEN or not ro.is_file():
                        err_s = f"voxel cluster {k} rc {rc}: {err.strip()[-160:]}"
                        break
                    cooked.append(load_any_mesh(ro, weld=True))
                if err_s:
                    tries.append({"n_res": int(n_res), "error": err_s})
                    break
                Vs_, Fs_, off_ = [], [], 0
                for Vk, Fk in cooked:
                    Vs_.append(Vk)
                    Fs_.append(Fk + off_)
                    off_ += len(Vk)
                Vr, Fr = np.vstack(Vs_), np.vstack(Fs_)
                try:
                    dropped_float: dict = {}
                    weld = _weld_args(an)
                    Vu, Fu, Iu = exact_union(tparts + [(Vr, Fr)], dropped_float,
                                             **({"weld": weld} if weld else {}))
                except Exception as e:
                    tries.append({"n_res": int(n_res), "error": f"union: {e}"[:200]})
                    break
                Vu, Fu, Iu = with_face(Vu, Fu, Iu)
                tries.append({"n_res": int(n_res), "residual_tris": int(len(Fr)), "out_tris": int(len(Fu)),
                              "floating_dropped": dropped_float or None,
                              "weld_solids": (weld or {}).get("solids", 0)})
                if budget is None:
                    best = (Vu, Fu, Iu)
                    best_welds = (weld or {}).get("solids", 0)
                    break
                if len(Fu) <= budget and (best is None or len(Fu) > len(best[1])):
                    best = (Vu, Fu, Iu)
                    best_face = (list(face_force), dict(face_doc))
                    best_welds = (weld or {}).get("solids", 0)
                if budget * (1 - BUDGET_BAND) <= len(Fu) <= budget:
                    break
                n_new = int(round(n_res + (budget * (1 - BUDGET_BAND / 2) - len(Fu)) * max(0.3, len(Fr) / max(len(Fu) - t_tris - face_tris, 1))))
                if face_patch is not None:
                    # FYM-FS8: the face join makes the count jump (refined cut + patch); keep the secant step bounded
                    n_new = int(min(max(n_new, n_res // 4), 4 * n_res))
                if len(Fu) > budget and n_new >= n_res * (1 - BUDGET_SHRINK):
                    # stalled over the budget (the cook's count moves in steps; the union seams do not shrink with
                    # it): shrink the residual share by a fixed fraction instead
                    n_new = int(n_res * (1 - BUDGET_SHRINK))
                if n_new == n_res or n_new < 16:
                    break
                n_res = n_new
            if best is not None:
                Vo, Fo, Fid = best
                doc["weld_solids"] = best_welds
                if budget is not None and face_patch is not None:
                    face_force[:] = best_face[0]
                    face_doc.update(best_face[1])
                join = "exact union (manifold3d) of the terms + the voxel-cooked residual solid"
                break
            if step < COARSEN_STEPS:
                coarsened += 1
                level = T.Level(name, budget, lvl0.resolution * 2 ** coarsened)
        doc["term_detail_coarsened_steps"] = coarsened
        doc["residual_tries"] = tries
        if Vo is None:
            return {**doc, "status": "declined", "obj": None,
                    "declined_why": next((t["error"] for t in tries[::-1] if "error" in t),
                                         "no residual share lands under the budget (union of terms + voxel residual)")}
    facts = mesh_facts(Vo, Fo)
    n_out = int(len(Fo))
    reached = n_out > 0 and (budget is None or (budget * (1 - BUDGET_BAND) <= n_out <= budget))
    declined = None
    if n_out == 0:      # an empty mesh passes the budget and watertight checks below
        declined = "empty output: no drawable term and no residual solid gave any face"
    elif budget is not None and n_out > budget:
        declined = f"{n_out} triangles > budget {budget}"
    elif facts["boundary_edges"] or facts["nonmanifold_edges"]:
        declined = f"not watertight: {facts['boundary_edges']} boundary / {facts['nonmanifold_edges']} non-manifold edges"
    mesh = out_dir / f"level_{name}.obj"
    quads = 0
    if declined is None:
        if FLIP_PLANAR:
            Fo, nfl = planar_delaunay_flips(Vo, Fo, Fid, list(quad_ids) + list(face_force))
            doc["planar_flips"] = int(nfl)
        force = list(face_force) + (list(head_force) if (head_t is not None and head_t.get("cage_solid")) else [])
        polys = pair_quads(Vo, Fo, Fid, list(quad_ids) + list(face_force), force_ids=force or None)
        quads = sum(1 for p in polys if len(p) == 4)
        if face_patch is not None and face_doc.get("drawn"):
            import scene_face as SF
            face_doc["loops_measured"] = SF.face_loops(Vo, polys, face_patch)
        if head_t is not None and head_t.get("cage_solid"):
            face_doc = {"term": head_t["id"], "drawn": True, "cage": head_cage["name"],
                        "loops_measured": SH.head_loops(Vo, polys, SH.head_features(an, head_t))}
        _save_poly_obj(mesh, Vo, polys)
        doc["faces_written"] = len(polys)
    return {**doc, "status": "declined" if declined else "ok", "declined_why": declined, "join": join,
            "obj": mesh.name if declined is None else None, "tris": n_out, "budget_reached": bool(reached),
            "budget_band": BUDGET_BAND, "watertight": {"output_boundary_edges": facts["boundary_edges"],
                                                       "output_nonmanifold_edges": facts["nonmanifold_edges"]},
            "components": facts["components"], "quads_after_pairing": int(quads),
            **({"face": face_doc} if face_doc else {}), **({"box_grid": dict(box_doc)} if box_doc else {})}


__all__ = ["analyse_scene", "emit_scene_level", "scene_doc", "save_face_parts", "residual_solid", "exact_union",
           "mesh_facts"]
