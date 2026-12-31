"""FYM-FS1 terms engine: ONE found program -> the whole level ladder (scripts/structure/run.py --engine terms / --levels).

1. load + exact-weld; per-face visibility from `fymesher visibility` (fix 2: shares are visible-exterior shares);
2. cull edge-connected components no camera sees (fix 4: before any search or cooking);
3. regions = the remaining components (largest visible area first, at most MAX_REGIONS; smaller than MIN_REGION_SHARE
   of the visible area: residual); each region is explained by `terms.search` (every registered term family on the ONE
   common loss + MDL price); a single-component input also gets the spike's inverse-CSG program as a `csg_program`
   candidate (hint) when manifold3d is installed;
4. per level (a triangle budget or 'min'): every accepted term is drawn at the level (detail under the level's
   resolution dropped by the term), a term is kept only when it PAYS (fix 3: its triangles <= max(rho x its explained
   visible area, RESIDUAL_MIN_TRIS), rho = level budget / total visible area) and its component is explained as a
   WHOLE (FYM-FS1b watertight join: the component's terms are joined by an exact union, never cut into a closed
   surface); every other component is cooked whole with `fymesher decimate` (or `fymesher voxel --faces` when the
   decimate stalls or opens it) to the budget left over; the budget is HARD (terms coarsened first, then the
   cook; still over -> the level declines, run.py exit 10); the program's curves / edges / rims are written as a
   guides.json (version 1) per level for the non-function arms.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np

import terms as T

MAX_REGIONS = 32
MIN_REGION_SHARE = 0.003
EXPENSIVE_MAX_REGIONS = 2     # FS3 families (deformed, horn) are tried on the 2 largest regions only (speed: 15-40 s each)
EXPENSIVE_MIN_SHARE = 0.10    # ... and only on a region holding >= 10 % of the visible area
RESIDUAL_MIN_TRIS = 12
H_DIAG_DIV = 256.0


def _save_obj(path: Path, V: np.ndarray, F: np.ndarray) -> None:
    with open(path, "w") as f:
        for s in range(0, len(V), 50_000):
            f.write("".join(f"v {x:.9g} {y:.9g} {z:.9g}\n" for x, y, z in V[s:s + 50_000]))
        for s in range(0, len(F), 50_000):
            f.write("".join(f"f {a + 1} {b + 1} {c + 1}\n" for a, b, c in F[s:s + 50_000]))


def _sub(V: np.ndarray, F: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    Fm = F[mask]
    used, inv = np.unique(Fm, return_inverse=True)
    return V[used], inv.reshape(Fm.shape).astype(np.int64)


def analyse(V: np.ndarray, F: np.ndarray, vis: np.ndarray | None, hints_single: list | None = None,
            fixes: tuple[str, ...] = ("visible", "cull", "pay"), opt_in: tuple[str, ...] = (),
            regions_mode: str = "whole") -> dict[str, Any]:
    """Search the program once (level independent). `opt_in` (FYM-FS11, run.py --families +name): opt-in families
    that join the search (whole-shape families compete by description length, terms.search). `regions_mode` (FYM-FS13,
    run.py --regions): 'whole' = today; 'partial' = a searched component that is not explained as a whole also gets
    primitive region proposals inside it (region_partial.propose), accepted region by region."""
    from fym_io import mesh_components
    c = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    area = 0.5 * np.linalg.norm(c, axis=1)
    w = area * (vis if (vis is not None and "visible" in fixes) else 1.0)
    nc, clab = mesh_components(V, F)
    culled = {"components": 0, "faces": 0}
    keep = np.ones(len(F), bool)
    if vis is not None and "cull" in fixes and nc > 1:
        ca = np.bincount(clab, weights=area, minlength=nc)
        cv = np.bincount(clab, weights=area * vis, minlength=nc)
        hid = cv < 0.01 * np.maximum(ca, 1e-30)
        if hid.any() and not hid.all():
            keep = ~hid[clab]
            culled = {"components": int(hid.sum()), "faces": int((~keep).sum())}
    e = np.linalg.norm(V[F[:, [1, 2, 0]]] - V[F], axis=2)
    # resolution h: the median edge, but never coarser than diag / H_DIAG_DIV (long CAD triangles must not loosen
    # the loss, which is measured in units of h)
    h = min(float(np.median(e)), float(np.linalg.norm(V.max(0) - V.min(0))) / H_DIAG_DIV)
    wtot = max(float(w[keep].sum()), 1e-30)
    comp_w = np.bincount(clab, weights=np.where(keep, w, 0.0), minlength=nc)
    order = [int(i) for i in np.argsort(-comp_w, kind="stable") if comp_w[i] > 0]
    regions = []
    for rank, cid in enumerate(order):
        share = float(comp_w[cid] / wtot)
        fm = (clab == cid) & keep
        if rank >= MAX_REGIONS or share < MIN_REGION_SHARE:
            regions.append({"component": cid, "visible_share": share, "searched": False, "faces": np.nonzero(fm)[0]})
            continue
        Vr, Fr = _sub(V, F, fm)
        hints = {"csg_programs": hints_single} if (hints_single and nc == 1) else {}
        if opt_in:
            hints["opt_in"] = tuple(opt_in)
        reg = T.Region(Vr, Fr, None if vis is None or "visible" not in fixes else vis[fm], h, hints)
        prog = T.search(reg, expensive=rank < EXPENSIVE_MAX_REGIONS and share >= EXPENSIVE_MIN_SHARE)
        expl = np.zeros(len(F), bool)
        expl[np.nonzero(fm)[0][prog.explained]] = True
        row = {"component": cid, "visible_share": share, "searched": True, "faces": np.nonzero(fm)[0],
               "program": prog, "region": reg, "explained_faces": expl}
        if prog.alternative is not None:          # FYM-FS11: the losing program of the description-length comparison
            ea = np.zeros(len(F), bool)
            ea[np.nonzero(fm)[0][prog.alternative.explained]] = True
            row["alt_explained_faces"] = ea
        if regions_mode == "partial":
            ws = float(w[fm].sum())
            unexpl = float(w[fm & ~expl].sum()) / max(ws, 1e-30)
            if not prog.accepted or unexpl > COMPONENT_RESIDUAL_MAX:
                row["partial"] = _partial_proposals(V, F, fm, h, w)
        regions.append(row)
    an = {"V": V, "F": F, "w": w, "vis": vis, "keep": keep, "culled_hidden": culled, "h": h, "regions": regions,
          "visible_area": wtot, "area": float(area[keep].sum()), "diag": float(np.linalg.norm(V.max(0) - V.min(0)))}
    if regions_mode == "partial":
        an["regions_mode"] = "partial"
    return an


def _partial_proposals(V: np.ndarray, F: np.ndarray, fm: np.ndarray, h: float, w: np.ndarray) -> list[dict[str, Any]]:
    """FYM-FS13: region proposals inside one component (global face ids), with their visible share."""
    import region_partial as RP
    gid = np.nonzero(fm)[0]
    Vr, Fr = _sub(V, F, fm)
    props = RP.propose(Vr, Fr, h, T.ACCEPT_LOSS, T.MDL_COVER_H, T.W_NRM)
    for p in props:
        p["faces"] = gid[p["faces"]]
        p["emittable"] = p["kind"] in RP.EMIT_KINDS
        if p["accepted"] and not p["emittable"]:
            p["why"] += f"; detected but not drawn: a {p['kind']} is not defined by its boundary (FS13 draws ruled " \
                        "surfaces only: " + ", ".join(RP.EMIT_KINDS) + ")"
        p["visible_share_of_component"] = float(w[p["faces"]].sum() / max(float(w[fm].sum()), 1e-30))
    return props


def partial_props(an: dict[str, Any]) -> list[dict[str, Any]]:
    """FYM-FS13: every region proposal of the run, in a stable order (component rank, then detection order)."""
    out = []
    for r in an["regions"]:
        for p in r.get("partial") or []:
            out.append({**p, "component": r["component"]})
    return out


def partial_explained_share(an: dict[str, Any]) -> float:
    """FYM-FS13: visible share of the accepted, drawable partial regions that the whole-component programs do not
    already explain (no double count when a component's program is accepted but leaves > 3 % unexplained)."""
    m = np.zeros(len(an["F"]), bool)
    for p in partial_props(an):
        if p["accepted"] and p["emittable"]:
            m[p["faces"]] = True
    for r in an["regions"]:
        if r.get("searched") and r["program"].accepted:
            m &= ~r["explained_faces"]
    return float(an["w"][m].sum()) / an["visible_area"]


def explained_visible_share(an: dict[str, Any]) -> float:
    w, s = an["w"], 0.0
    for r in an["regions"]:
        if r.get("searched") and r["program"].accepted:
            s += float(w[r["explained_faces"]].sum())
    return s / an["visible_area"]


def program_view(an: dict[str, Any]) -> list[dict[str, Any]]:
    out = []
    for r in an["regions"]:
        if not r.get("searched"):
            continue
        prog = r["program"]
        w = an["w"]
        fam = T.families()
        for t in T.program_doc(prog):
            if getattr(fam[t["family"]], "whole_shape", False):     # FYM-FS11: the description is in its own file
                p = {"summary": t["params"].get("summary"), "rungs": 1 + len(t["params"].get("ladder") or []),
                     "rung_patches": [len(d["patches"]) for d in [t["params"]] + list(t["params"].get("ladder") or [])],
                     "rung_curves": [len(d["curves"]) for d in [t["params"]] + list(t["params"].get("ladder") or [])]}
                if prog.mdl is not None:
                    p["mdl"] = prog.mdl
                out.append({"component": r["component"], "family": t["family"], "math": t["math"], "params": p,
                            "complexity": t["complexity"], "loss_h": t["loss"], "loss_parts": t["loss_parts"],
                            "region_accepted": prog.accepted, "region_program_loss_h": prog.loss,
                            "explained_visible_share": float(w[r["explained_faces"]].sum() / an["visible_area"])})
                continue
            p = {k: v for k, v in t["params"].items() if k != "terms"}
            if "terms" in t["params"]:
                p["csg_terms"] = [{"op": x.get("op", "add"), "spec": x["spec"]} for x in t["params"]["terms"]]
            out.append({"component": r["component"], "family": t["family"], "math": t["math"], "params": p,
                        "complexity": t["complexity"], "loss_h": t["loss"], "loss_parts": t["loss_parts"],
                        "region_accepted": prog.accepted, "region_program_loss_h": prog.loss,
                        "explained_visible_share": float(w[r["explained_faces"]].sum() / an["visible_area"])})
        if prog.mdl is not None and not any(getattr(fam[t.family], "whole_shape", False) for t in prog.terms):
            out.append({"component": r["component"], "family": "(description-length comparison)", "mdl": prog.mdl})
    return out


COMPONENT_RESIDUAL_MAX = 0.03   # a component is replaced by its terms only when <= 3 % of its visible area is unexplained
COARSEN_STEPS = 8               # budget guard (a): term detail is dropped by doubling the level resolution up to 8 times


def boundary_edge_count(V: np.ndarray, F: np.ndarray) -> int:
    """Edges used by exactly one face after an exact weld of coincident vertices (0 = closed / watertight)."""
    from fym_io import exact_weld_vf
    if len(F) == 0:
        return 0
    _, Fw = exact_weld_vf(np.asarray(V, float), np.asarray(F, np.int64))
    E = np.sort(np.vstack([Fw[:, [0, 1]], Fw[:, [1, 2]], Fw[:, [2, 0]]]), axis=1)
    _, cnt = np.unique(E, axis=0, return_counts=True)
    return int((cnt == 1).sum())


def union_parts(parts: list[tuple[np.ndarray, np.ndarray]]) -> tuple[np.ndarray, np.ndarray, str]:
    """Exact union of closed term meshes (manifold3d, optional dependency); without it the closed shells are
    concatenated (still 0 boundary edges, but overlapping): the method is reported."""
    if len(parts) == 1:
        return np.asarray(parts[0][0], float), np.asarray(parts[0][1], np.int64), "single term"
    try:
        import manifold3d as m3d
    except ImportError:
        m3d = None
    if m3d is not None:
        try:
            acc = None
            for V, F in parts:
                m = m3d.Manifold(m3d.Mesh(vert_properties=np.asarray(V, np.float32),
                                          tri_verts=np.asarray(F, np.uint32)))
                if m.status() != m3d.Error.NoError or m.is_empty():
                    raise ValueError("term mesh is not a manifold solid")
                acc = m if acc is None else acc + m
            mm = acc.to_mesh()
            V = np.asarray(mm.vert_properties, float)[:, :3]
            F = np.asarray(mm.tri_verts, np.int64)
            if len(F):
                return V, F, "exact union (manifold3d)"
        except Exception:  # fall through to the concatenation
            pass
    Vs, Fs, off = [], [], 0
    for V, F in parts:
        Vs.append(np.asarray(V, float))
        Fs.append(np.asarray(F, np.int64) + off)
        off += len(V)
    return np.vstack(Vs), np.vstack(Fs), "concatenated closed shells (manifold3d not installed: overlapping)"


def _cook(cli: Path, V: np.ndarray, F: np.ndarray, rb: int, work: Path, name: str, timeout_s: int,
          closed_in: bool) -> dict[str, Any]:
    """Budget guard (b): decimate the residual to rb; when that stalls above rb or opens a closed residual, voxel remesh
    + QEM to rb (`fymesher voxel --faces` remeshes the residual)."""
    from fym_io import CLI_WRITTEN, _run_fymesher, load_any_mesh
    work.mkdir(parents=True, exist_ok=True)
    ri = work / f"residual_{name}.obj"
    _save_obj(ri, V, F)
    tried, failures = [], []
    for method in ("decimate", "voxel"):
        ro = work / f"residual_{name}.{method}.obj"
        ro.unlink(missing_ok=True)
        # FYM-DC1: `--stall-recovery off` keeps this guard's rule "decimate stalls -> voxel + QEM" (the CLI default
        # since DC1 contracts past a stall and can reach the budget with a broken shape)
        args = ([method, str(ri), "-o", str(ro), "--target-faces", str(rb), "--stall-recovery", "off"] if method == "decimate"
                else [method, str(ri), "-o", str(ro), "--faces", str(rb)])
        try:
            rc, _, err = _run_fymesher(cli, args, timeout_s)
            if rc not in CLI_WRITTEN or not ro.is_file():
                raise ValueError(f"exit {rc}, no usable output: {err.strip()[-120:]}".rstrip(": "))
            Vc, Fc = load_any_mesh(ro, weld=False)
            if not len(Fc):
                raise ValueError("empty output")
        except (OSError, ValueError, IndexError) as e:
            failures.append(f"{name} {method} target {rb}: {e}")
            tried.append(failures[-1])
            continue
        be = boundary_edge_count(Vc, Fc)
        ok = len(Fc) <= rb and (be == 0 or not closed_in)
        tried.append(f"{method}: {len(Fc)} tris, {be} boundary edges" + ("" if ok else " (rejected)"))
        if ok:
            recipe = (f"fymesher decimate --target-faces {rb}" if method == "decimate" else
                      f"fymesher voxel --faces {rb} (voxel remesh + QEM: the decimate stalled or opened the residual)")
            return {"ok": True, "V": Vc, "F": Fc, "recipe": recipe, "tried": tried, "failures": failures}
    return {"ok": False, "recipe": None, "tried": tried, "failures": failures}


def emit_level(an: dict[str, Any], budget: int | None, out_dir: Path, name: str, cli: Path | None, timeout_s: int,
               fixes: tuple[str, ...], force_whole: bool = False) -> dict[str, Any]:
    """Draw the program at one level, cook the residual, write level_<name>.obj + guides_<name>.json.

    WATERTIGHT JOIN (FYM-FS1b): a component is replaced by its terms only as a WHOLE (<= COMPONENT_RESIDUAL_MAX of its
    visible area unexplained); its terms are joined by an exact union; every other kept component is cooked whole, so
    no open ring is ever cut out of a closed surface. HARD BUDGET (budget given): (a) term detail is dropped level by
    level (resolution doubled) until terms + the residual floor fit; (b) the residual is cooked to what is left
    (decimate; voxel + QEM when decimate stalls or opens it); (c) still over, or a closed input would come out open:
    the level DECLINES (no mesh; run.py exits 10, the router takes another arm)."""
    V, F, w = an["V"], an["F"], an["w"]
    lvl0 = T.Level.for_budget(budget, an["area"], an["diag"], name)
    rho = (budget if budget is not None else max(60, int(round(0.001 * len(F))))) / an["visible_area"]
    keep = an["keep"]
    closed_in = boundary_edge_count(V, F[keep]) == 0
    cands = []
    per_term = []
    for r in an["regions"]:
        if not r.get("searched") or not r["program"].accepted:
            continue
        comp = np.zeros(len(F), bool)
        comp[r["faces"]] = True
        unexpl = float(w[comp & ~r["explained_faces"]].sum() / max(float(w[comp].sum()), 1e-30))
        cands.append({"r": r, "comp": comp, "unexpl": unexpl, "a_expl": float(w[r["explained_faces"]].sum())})

    def pick(c: dict[str, Any], level: T.Level) -> tuple[Any, np.ndarray, dict[str, Any] | None]:
        """FYM-FS11: a region whose program won a description-length comparison is re-priced AT THIS LEVEL (delta =
        max(h, CHORD_FRAC x level resolution)): the whole-shape term vs the greedy program (or the null program =
        cooked) drawn at the level; the lower description length is drawn."""
        r = c["r"]
        prog = r["program"]
        if prog.mdl is None or not any(getattr(T.families()[t.family], "whole_shape", False) for t in prog.terms):
            return prog, r["explained_faces"], None
        key = (int(r["component"]), level.budget, round(level.resolution, 12))
        if key not in _pick_cache:
            reg = r["region"]
            delta = max(reg.h, T.CHORD_FRAC * level.resolution)
            bw = T.program_bits(reg, prog.terms, level, delta)
            alt = prog.alternative
            ba = T.program_bits(reg, alt.terms, level, delta) if alt is not None else T.description_bits(reg, [], 0, delta)
            em_w = T.emit_program(prog, level)
            whole_wins = len(em_w.F) > 0 and (bw["bits"] <= ba["bits"] or force_whole)
            row = {"delta": delta, "whole_bits": round(bw["bits"], 1), "whole_k": bw["k"],
                   "alt": "greedy" if alt is not None else "null (cooked)", "alt_bits": round(ba["bits"], 1),
                   "alt_k": ba["k"], **({"forced": "the shorter program cannot be drawn within this level's budget "
                                                    "(the level declined): the whole-shape term is drawn"}
                                         if force_whole and bw["bits"] > ba["bits"] else {}),
                   "winner": prog.terms[0].family if whole_wins else
                   ("greedy" if alt is not None else "null (cooked)")}
            if whole_wins:
                _pick_cache[key] = (prog, r["explained_faces"], row)
            elif alt is not None:
                _pick_cache[key] = (alt, r["alt_explained_faces"], row)
            else:
                _pick_cache[key] = (T.Program([], float("inf"), np.zeros(len(prog.explained), bool), False),
                                    np.zeros(len(F), bool), row)
        return _pick_cache[key]

    _pick_cache: dict[Any, Any] = {}

    def draw(level: T.Level) -> list[dict[str, Any]]:
        out = []
        for c in cands:
            prog_l, expl_l, mrow = pick(c, level)
            c = {**c, "prog": prog_l, "mdl_level": mrow}
            if mrow is not None:
                comp = c["comp"]
                c["unexpl"] = float(w[comp & ~expl_l].sum() / max(float(w[comp].sum()), 1e-30))
                c["a_expl"] = float(w[expl_l].sum())
                if not prog_l.terms:
                    c["unexpl"] = 1.0
            em = T.emit_program(prog_l, level)
            pays_up_to = max(rho * c["a_expl"], RESIDUAL_MIN_TRIS)
            whole = c["unexpl"] <= COMPONENT_RESIDUAL_MAX
            union, tris = None, len(em.F)
            if whole and prog_l.terms:  # price the mesh that is emitted: after the union, not before it
                fam = T.families()
                pieces = []
                for t in prog_l.terms:
                    e1 = fam[t.family].emit(t.params, level)
                    pieces.append((e1.V, e1.F))
                union = union_parts(pieces)
                tris = len(union[1])
            pays = tris <= pays_up_to or "pay" not in fixes or budget is None
            out.append({**c, "em": em, "union": union, "tris": int(tris), "pays": pays, "whole": whole,
                        "pays_up_to": pays_up_to, "emitted": bool(pays and whole)})
        return out

    drawn = draw(lvl0)
    level_used = lvl0
    coarsened = 0
    demoted = 0
    if budget is not None:
        for k in range(1, COARSEN_STEPS + 1):
            t_tris = sum(d["tris"] for d in drawn if d["emitted"])
            res_left = keep & ~np.any([d["comp"] for d in drawn if d["emitted"]] or [np.zeros(len(F), bool)], axis=0)
            floor = RESIDUAL_MIN_TRIS if res_left.any() else 0
            if t_tris + floor <= budget or t_tris == 0:
                break
            level_used = T.Level(name, budget, lvl0.resolution * 2 ** k)
            drawn = draw(level_used)
            coarsened = k
        # still over: the components whose terms buy the least visible area per triangle go to the residual cook
        demoted = 0
        order = sorted((d for d in drawn if d["emitted"]), key=lambda d: d["a_expl"] / max(d["tris"], 1))
        for d in order:
            t_tris = sum(x["tris"] for x in drawn if x["emitted"])
            res_left = keep & ~np.any([x["comp"] for x in drawn if x["emitted"]] or [np.zeros(len(F), bool)], axis=0)
            floor = RESIDUAL_MIN_TRIS if res_left.any() else 0
            if t_tris + floor <= budget:
                break
            d["emitted"] = False
            d["demoted"] = True
            demoted += 1
    parts, strokes, loops, dropped = [], [], [], []
    res_mask = keep.copy()
    prog_tris = 0
    for d in drawn:
        r, em = d["r"], d["em"]
        prog_l = d.get("prog", r["program"])
        why = ("emitted" if d["emitted"] else
               "cooked: the budget cannot hold its terms (budget guard)" if d.get("demoted") else
               (f"cooked whole: {d['unexpl']:.1%} of the component is unexplained (watertight join)" if not d["whole"]
                else "cooked: its triangles do not pay (fix 3)"))
        row = {"component": r["component"], "families": [t.family for t in prog_l.terms],
               "tris": d["tris"], "pays_up_to": round(d["pays_up_to"], 1), "emitted": d["emitted"],
               "unexplained_share": round(d["unexpl"], 4), "why": why, "dropped_detail": em.dropped}
        if d.get("mdl_level") is not None:
            row["description_length"] = d["mdl_level"]
        if d["emitted"]:
            Vu, Fu, how = d["union"]
            row.update(join=how)
            parts.append((Vu, Fu))
            prog_tris += len(Fu)
            strokes += [{**s, "id": f"c{r['component']}_{s['id']}"} for s in em.strokes]
            loops += [{**lp, "id": f"c{r['component']}_{lp['id']}"} for lp in em.loops]
            dropped += em.dropped
            res_mask &= ~d["comp"]
        per_term.append(row)
    residual: dict[str, Any] = {"faces_in": int(res_mask.sum()), "recipe": None, "tris": 0}
    failures = []
    declined = None
    if res_mask.any():
        res_share = float(w[res_mask].sum() / an["visible_area"])
        rb = (max(RESIDUAL_MIN_TRIS, int(round(0.001 * len(F)))) if budget is None
              else int(budget) - prog_tris)
        residual.update(visible_share=res_share, budget=int(rb))
        Vr, Fr = _sub(V, F, res_mask)
        res_closed = boundary_edge_count(Vr, Fr) == 0
        if res_share < 1e-4 and prog_tris > 0:
            residual["recipe"] = "dropped (visible share < 0.01 %; whole components)"
        elif rb < 4:
            declined = f"no budget left for the residual ({rb} triangles after {prog_tris} term triangles)"
        elif an.get("regions_mode") == "partial" and (len(Fr) <= rb or cli is not None):
            pc = _partial_cook(an, cli, Vr, Fr, res_mask, rb, out_dir / "work", name, timeout_s, res_closed,
                               Level_res=lvl0.resolution)
            residual["partial"] = pc["report"]
            failures = pc["failures"]
            if "tried" in pc:
                residual["tried"] = pc["tried"]
            if pc["ok"]:
                off = sum(len(Fp) for _, Fp in parts)
                k_new = int(pc.get("redrawn", 0))
                residual["partial"]["redrawn_face_range"] = [off + len(pc["F"]) - k_new, off + len(pc["F"])]
                parts.append((pc["V"], pc["F"]))
                residual.update(recipe=pc["recipe"], tris=int(len(pc["F"])))
            else:
                residual["recipe"] = "FAILED"
                declined = f"the residual cannot be cooked to {rb} triangles: " + "; ".join(pc.get("tried") or [])
        elif len(Fr) <= rb:
            parts.append((Vr, Fr))
            residual.update(recipe="kept as is (already under its budget)", tris=int(len(Fr)))
        elif cli is None:
            residual["recipe"] = "not cooked (no fymesher CLI)"
            declined = f"the residual cannot be cooked to {rb} triangles: no fymesher CLI ({len(Fr)} triangles left)"
        else:
            ck = _cook(cli, Vr, Fr, rb, out_dir / "work", name, timeout_s, res_closed)
            residual["tried"] = ck["tried"]
            failures = ck["failures"]
            if ck["ok"]:
                parts.append((ck["V"], ck["F"]))
                residual.update(recipe=ck["recipe"], tris=int(len(ck["F"])))
            else:
                residual["recipe"] = "FAILED"
                declined = f"the residual cannot be cooked to {rb} triangles: " + "; ".join(ck["tried"])
    Vs, Fs, off = [], [], 0
    for Vp, Fp in parts:
        Vs.append(np.asarray(Vp, float))
        Fs.append(np.asarray(Fp, np.int64) + off)
        off += len(Vp)
    n_out = int(sum(len(f) for f in Fs))
    Vo = np.vstack(Vs) if Vs else np.zeros((0, 3))
    Fo = np.vstack(Fs) if Fs else np.zeros((0, 3), np.int64)
    be_out = boundary_edge_count(Vo, Fo)
    if declined is None and budget is not None and n_out > int(budget):
        declined = f"{n_out} triangles > budget {budget} after dropping term detail and cooking the residual"
    if declined is None and closed_in and be_out > 0:
        declined = f"the closed input would come out with {be_out} boundary edges"
    if (declined is not None and not force_whole
            and any(d.get("mdl_level") and d["mdl_level"]["winner"] != d["r"]["program"].terms[0].family for d in drawn)):
        # FYM-FS11: a program that cannot be drawn within the budget has no finite description at this level
        retry = emit_level(an, budget, out_dir, name, cli, timeout_s, fixes, force_whole=True)
        if failures:
            retry["cook_failures"] = failures + retry.get("cook_failures", [])
        return retry
    mesh = out_dir / f"level_{name}.obj"
    guides = out_dir / f"guides_{name}.json"
    if Vs and declined is None:
        _save_obj(mesh, Vo, Fo)
    g = T.guides_doc(T.Emission(np.zeros((0, 3)), np.zeros((0, 3)), strokes, loops), "input")
    guides.write_text(json.dumps(g, indent=1, sort_keys=True) + "\n")
    return {"level": name, "budget": "min" if budget is None else int(budget), "resolution": lvl0.resolution,
            **({"cook_failures": failures} if failures else {}),
            "resolution_used": level_used.resolution, "term_detail_coarsened_steps": coarsened,
            "components_moved_to_residual": demoted,
            "budget_reached": bool(budget is None or n_out <= int(budget)),
            "over_budget": bool(budget is not None and n_out > int(budget)),
            "status": "declined" if declined else "ok", "declined_why": declined,
            "watertight": {"input_closed": closed_in, "output_boundary_edges": be_out},
            "obj": mesh.name if (Vs and declined is None) else None, "guides": guides.name, "tris": n_out,
            "program_tris": int(prog_tris), "residual_tris": int(residual["tris"]), "per_region": per_term,
            "residual": residual, "dropped_detail": dropped}


PARTIAL_RECOOK = 3   # FYM-FS13: cook -> redraw the regions -> cook again with the faces the regions freed (at most 3 cooks)


def _partial_cook(an: dict[str, Any], cli: Path | None, Vr: np.ndarray, Fr: np.ndarray, res_mask: np.ndarray, rb: int,
                  work: Path, name: str, timeout_s: int, res_closed: bool, Level_res: float) -> dict[str, Any]:
    """FYM-FS13 --regions partial: the residual is cooked as today; then every accepted ruled region is redrawn from
    its boundary on the cooked mesh (region_partial.apply_to_mesh), which frees faces; the residual is cooked again at
    a budget scaled by the freed share (bounded), and the last result within rb is kept. The first cook is exactly
    today's cook; a redraw that would open a closed residual is undone as a whole."""
    import region_partial as RP
    props = partial_props(an)
    F = an["F"]
    gid = np.nonzero(res_mask)[0]
    lab_all = np.full(len(F), -1, np.int64)
    for k, p in enumerate(props):
        if p["accepted"] and p["emittable"]:
            lab_all[p["faces"]] = k
    in_lab = lab_all[gid]
    in_C = an["V"][F[gid]].mean(1)
    report: dict[str, Any] = {"cooks": []}
    best = None
    tried: list[str] = []
    failures = []
    target = int(rb)
    for it in range(PARTIAL_RECOOK):
        if len(Fr) <= target:
            Vc, Fc, recipe = Vr, Fr, "kept as is (already under its budget)"
        else:
            if cli is None:
                break
            ck = _cook(cli, Vr, Fr, target, work, f"{name}_p{it}", timeout_s, res_closed)
            tried += ck["tried"]
            failures += ck["failures"]
            if not ck["ok"]:
                break
            Vc, Fc, recipe = ck["V"], ck["F"], ck["recipe"]
        if (in_lab >= 0).any():
            Vp, Fp, rows = RP.apply_to_mesh(Vc, Fc, props, in_C, in_lab, an["h"], Level_res, res_closed)
        else:
            Vp, Fp, rows = Vc, Fc, []
        undone = None
        if len(Fp) != len(Fc) and boundary_edge_count(Vp, Fp) > boundary_edge_count(Vc, Fc):
            undone = "the redraw would open the mesh: undone"
            Vp, Fp = Vc, Fc
        report["cooks"].append({"cook_budget": target, "cooked_tris": int(len(Fc)), "after_regions_tris": int(len(Fp)),
                                "pieces": rows, **({"undone": undone} if undone else {})})
        if len(Fp) <= rb:
            best = (Vp, Fp, recipe + (f"; {sum(1 for r in rows if r.get('emitted'))} region piece(s) redrawn "
                                      f"from their boundary (FYM-FS13)" if len(Fp) < len(Fc) else ""),
                    0 if len(Fp) == len(Fc) and undone else sum(r.get("faces_after", 0) for r in rows
                                                                if r.get("emitted")))
        if len(Fp) >= len(Fc) or len(Fp) >= 0.98 * rb or len(Fr) <= target:
            break
        target = min(len(Fr), int(math.floor(target * rb / max(len(Fp), 1))))
    if best is None:
        return {"ok": False, "report": report, "tried": tried, "failures": failures}
    report["final_tris"] = int(len(best[1]))
    return {"ok": True, "V": best[0], "F": best[1], "recipe": best[2], "report": report, "tried": tried,
            "failures": failures, "redrawn": best[3]}  # the redrawn triangles are last


def parse_levels(s: str) -> list[int | None]:
    out: list[int | None] = []
    for x in s.split(","):
        x = x.strip()
        if not x:
            continue
        if x == "min":
            out.append(None)
            continue
        v = int(x)
        if v <= 0:
            raise ValueError(f"level budget must be > 0: {x}")
        out.append(v)
    if not out:
        raise ValueError("no level given")
    return out


def level_name(b: int | None) -> str:
    return "min" if b is None else str(int(b))


__all__ = ["analyse", "emit_level", "explained_visible_share", "program_view", "parse_levels", "level_name",
           "partial_props", "partial_explained_share"]
