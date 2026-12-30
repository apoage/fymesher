#!/usr/bin/env python3
"""Faces, heads and bodies on the function search (FYM-FS4): the FS1 terms engine with the `template` family
registered, plus the watertight join of a partial template with the rest of its region, plus per-level loop counts.

    python3 scripts/structure/terms/characters.py --in model.glb|obj --out DIR --levels min,2000,8000
        [--purpose general|deforming|low_poly] [--fymesher BIN] [--no-join] [--templates human_head,...]

Writes DIR/level_<b>.obj (the engine's output: terms concatenated with the cooked residual, as FS1 draws it),
DIR/level_<b>_joined.obj (where a template term explains part of a region: the template patch and the rest of the
region welded by the template spike's conformal seam stitch, scripts/spikes/template/stitch.py), DIR/level_<b>_quads.obj
(the template term's own quads) and DIR/characters.json (program, per level: plan, loops counted around each feature,
quad share, boundary / non-manifold edges of input and output, watertight verdict, seconds).

Partial coverage = the engine's region logic: the template term explains the faces near it (`terms.explained_mask`),
the search may add other terms for the rest, and what stays unexplained is cooked with `fymesher decimate`. The join
replaces the concatenation of the template region by the stitched mesh. The WATERTIGHT RULE (project goals): the
output must not open a hole the input did not have: `watertight_ok` = output boundary edges == 0 when the input
region was closed, else output boundary loops <= input boundary loops.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import terms as T  # noqa: E402
import terms.template as TT  # noqa: E402  (registers the family)
import terms.loops_measure as LM  # noqa: E402


def edge_stats(faces: list[list[int]] | np.ndarray) -> dict[str, int]:
    c: Counter = Counter()
    for f in faces:
        m = len(f)
        for i in range(m):
            a, b = int(f[i]), int(f[(i + 1) % m])
            if a != b:
                c[(a, b) if a < b else (b, a)] += 1
    bnd = [e for e, n in c.items() if n == 1]
    nm = sum(1 for n in c.values() if n > 2)
    # boundary loops = connected components of the boundary edge graph
    parent: dict[int, int] = {}

    def find(x: int) -> int:
        while parent.setdefault(x, x) != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    for a, b in bnd:
        parent[find(a)] = find(b)
    loops = len({find(a) for a, _ in bnd})
    return {"edges": len(c), "boundary_edges": len(bnd), "boundary_loops": loops, "non_manifold_edges": nm}


def watertight_ok(e_in: dict[str, int], e_out: dict[str, int]) -> bool:
    if e_in["boundary_edges"] == 0:
        return e_out["boundary_edges"] == 0
    return e_out["boundary_loops"] <= e_in["boundary_loops"]


def boundary_loops(faces) -> list[list[int]]:
    """Directed boundary loops (each boundary half-edge a -> b of a face, walked b -> ...)."""
    c: Counter = Counter()
    for f in faces:
        m = len(f)
        for i in range(m):
            a, b = int(f[i]), int(f[(i + 1) % m])
            c[(a, b) if a < b else (b, a)] += 1
    nxt: dict[int, list[int]] = {}
    for f in faces:
        m = len(f)
        for i in range(m):
            a, b = int(f[i]), int(f[(i + 1) % m])
            if c[(a, b) if a < b else (b, a)] == 1:
                nxt.setdefault(b, []).append(a)        # reversed: the fill must run opposite to the faces
    loops, used = [], set()
    for s0 in sorted(nxt):
        for t0 in nxt[s0]:
            if (s0, t0) in used:
                continue
            lp, a, b = [s0], s0, t0
            used.add((a, b))
            for _ in range(len(nxt) + 1):
                if b == s0:
                    break
                lp.append(b)
                cands = [x for x in nxt.get(b, []) if (b, x) not in used]
                if not cands:
                    lp = []
                    break
                a, b = b, cands[0]
                used.add((a, b))
            if len(lp) >= 3 and b == s0:
                loops.append(lp)
    return loops


def fill_loop_min_area(V: np.ndarray, lp: list[int]) -> list[list[int]]:
    """Min-area triangulation of a boundary polygon (the O(n^3) dynamic programme of Barequet-Sharir / Liepa 2003
    without the dihedral term; `fymesher clean`'s seal uses Liepa's full weight in Rust)."""
    n = len(lp)
    P = np.asarray(V, float)[lp]
    if n == 3:
        return [[lp[0], lp[1], lp[2]]]

    def area(i: int, j: int, k: int) -> float:
        return 0.5 * float(np.linalg.norm(np.cross(P[j] - P[i], P[k] - P[i])))
    W = np.zeros((n, n))
    O = np.full((n, n), -1, np.int64)
    for gap in range(2, n):
        for i in range(0, n - gap):
            j = i + gap
            best, bk = np.inf, -1
            for k in range(i + 1, j):
                w = W[i, k] + W[k, j] + area(i, k, j)
                if w < best:
                    best, bk = w, k
            W[i, j], O[i, j] = best, bk
    out: list[list[int]] = []
    stack = [(0, n - 1)]
    while stack:
        i, j = stack.pop()
        if j - i < 2:
            continue
        k = int(O[i, j])
        out.append([lp[i], lp[k], lp[j]])
        stack += [(i, k), (k, j)]
    return out


def seal_new_holes(V: np.ndarray, faces: list[list[int]], loops_in: int, max_loop: int = 400) -> tuple[list, dict]:
    """WATERTIGHT RULE repair after the stitch: keep the `loops_in` longest boundary loops (the input's own openings),
    close every other loop by a min-area triangulation (loops longer than `max_loop` edges are left and reported)."""
    loops = boundary_loops(faces)
    Vf = np.asarray(V, float)
    per = sorted(((float(np.linalg.norm(Vf[lp] - Vf[np.roll(lp, -1)], axis=1).sum()), lp) for lp in loops),
                 key=lambda x: -x[0])
    keep, fill = per[:loops_in], per[loops_in:]
    added, skipped = [], 0
    for _, lp in fill:
        if len(lp) > max_loop:
            skipped += 1
            continue
        added += fill_loop_min_area(Vf, lp)
    return faces + added, {"loops_before": len(loops), "kept_as_input_openings": len(keep),
                           "filled": len(fill) - skipped, "fill_tris": len(added), "too_long": skipped}


def save_poly(path: Path, V: np.ndarray, faces) -> None:
    with open(path, "w") as f:
        f.write("".join(f"v {x:.9g} {y:.9g} {z:.9g}\n" for x, y, z in np.asarray(V, float)))
        f.write("".join("f " + " ".join(str(int(i) + 1) for i in fc) + "\n" for fc in faces))


def template_terms(an: dict[str, Any]) -> list[tuple[dict[str, Any], T.Fit]]:
    out = []
    for r in an["regions"]:
        if r.get("searched") and r["program"].accepted:
            for t in r["program"].terms:
                if t.family == "template":
                    out.append((r, t))
    return out


def join_region(r: dict[str, Any], ft: T.Fit, em: T.Emission, budget: int, cli: Path | None,
                work: Path) -> dict[str, Any]:
    """Weld the template patch to the rest of its region (the spike's stitch: cut the input along the patch boundary,
    cook the remainder with `fymesher run builtin:remesh-budget` or `decimate`, conformal DP zipper)."""
    from terms._spikes import load
    st = load("template", ("stitch",))["stitch"]
    reg: T.Region = r.get("full_region", r["region"])
    if len(em.quads) == 0:
        return {"joined": False, "reason": "the level emits a triangle reduction (no quad patch to stitch)"}
    scale = float(ft.params["report"]["metrics"].get("scale_tpl", reg.diag))
    t0 = time.perf_counter()
    res = st.stitch_partial_template(reg.V, reg.F, em.V, em.quads, scale, int(budget), fymesher_bin=cli,
                                     work_dir=work)
    out = {"joined": bool(res.get("stitched")), "reason": res.get("reason"), "seconds": round(time.perf_counter() - t0, 2),
           "remainder_tool": res.get("remainder_tool"), "template_quads": res.get("template_quads"),
           "remainder_tris": res.get("remainder_tris"),
           "weld": {k: v for k, v in (res.get("weld_quality") or {}).items() if isinstance(v, (int, float, bool, str))}}
    out["V"], out["faces"] = res.get("V"), res.get("faces")
    return out


def split_partial(an: dict[str, Any], gate_fits: list[tuple[T.Region, T.Fit]]) -> list[dict[str, Any]]:
    """Partial coverage (a head on a bust / a plinth / a mask back): the engine accepts a region only when the WHOLE
    region's loss is under ACCEPT_LOSS, so a template that explains part of a region is never accepted there. Here
    such a region is split into the template's explained faces (accepted when the common loss of the template on
    THAT sub-region is under ACCEPT_LOSS) and the rest, which gets its own `terms.search` (other families) and
    otherwise the residual cook: the engine's region logic applied to the two parts."""
    notes = []
    fam = TT.TemplateTerm()
    for k, r in enumerate(list(an["regions"])):
        if not r.get("searched"):
            continue
        prog = r["program"]
        if prog.accepted and any(t.family == "template" for t in prog.terms):
            continue
        cands = [f for (reg, f) in gate_fits if reg is r["region"] and np.isfinite(f.loss)]
        if not cands:
            continue
        ft = min(cands, key=lambda f: f.loss)
        reg = r["region"]
        em = fam.emit(ft.params, T.fit_level(reg))
        m = T.explained_mask(reg, em.V, em.F)
        note: dict[str, Any] = {"component": r["component"], "template": ft.params["template"],
                                "whole_region_loss_h": round(float(ft.loss), 4), "explained_face_share": round(float(m.mean()), 4)}
        if m.sum() < 4 or m.all():
            note["split"] = "no (nothing or everything explained)"
            notes.append(note)
            continue
        sub_e = T._subregion(reg, m)
        loss_e, parts = T.common_loss(sub_e, em.V, em.F)
        note["sub_region_loss_h"] = round(float(loss_e), 4)
        note["sub_region_parts"] = {a: round(float(b), 4) for a, b in parts.items()}
        if loss_e > T.ACCEPT_LOSS:
            note["split"] = f"no (template loss on its own sub-region {loss_e:.3f} h > {T.ACCEPT_LOSS})"
            notes.append(note)
            continue
        g = np.asarray(r["faces"])
        fit_e = T.Fit("template", ft.params, float(loss_e), parts)
        expl_e = np.zeros(len(an["F"]), bool)
        expl_e[g[m]] = True
        r_e = {**r, "faces": g[m], "region": sub_e, "explained_faces": expl_e, "full_region": reg, "full_faces": g,
               "program": T.Program([fit_e], float(loss_e), np.ones(int(m.sum()), bool), True)}
        sub_r = T._subregion(reg, ~m)
        r_r = None
        if sub_r is not None:
            pr = T.search(sub_r)
            expl_r = np.zeros(len(an["F"]), bool)
            expl_r[g[~m][pr.explained]] = True
            r_r = {**r, "faces": g[~m], "region": sub_r, "explained_faces": expl_r, "program": pr}
            note["rest"] = {"faces": int((~m).sum()), "accepted": bool(pr.accepted),
                            "terms": [t.family for t in pr.terms], "loss_h": round(float(pr.loss), 4)}
        an["regions"][k] = r_e
        if r_r is not None:
            an["regions"].insert(k + 1, r_r)
        note["split"] = "yes"
        notes.append(note)
    return notes


def run(inp: Path, out: Path, levels: list[int | None], purpose: str, cli: Path | None, join: bool,
        template_ids: tuple[str, ...] | None = None, vis_on: bool = True, partial: bool = True) -> dict[str, Any]:
    import fym_io
    import terms_engine as TE
    out.mkdir(parents=True, exist_ok=True)
    work = out / "work"
    work.mkdir(exist_ok=True)
    t0 = time.perf_counter()
    V0, F0 = fym_io.load_any_mesh(inp, weld=True)
    V0, F0 = np.asarray(V0, float), np.asarray(F0, np.int64)
    vis = None
    if cli is not None and vis_on:
        welded = work / "input_welded.obj"
        TE._save_obj(welded, V0, F0)
        vis = fym_io.visibility_scores(cli, welded, len(F0), work)
    TT.DEFAULT_PURPOSE = purpose
    if template_ids:
        TT.TEMPLATE_IDS = tuple(template_ids)
    fits: list[dict[str, Any]] = []
    gate_fits: list[tuple[T.Region, T.Fit]] = []
    cur: list[T.Region] = []

    def on_fit(f: T.Fit) -> None:
        if f.family == "template":
            gate_fits.append((cur[-1], f))
            fits.append({"template": f.params["template"], "loss_h": f.loss,
                         "accepted_by_gate": bool(f.params.get("report", {}).get("accepted")),
                         "decline_reasons": f.params.get("report", {}).get("decline_reasons", [])[:3],
                         "seconds": f.params.get("report", {}).get("seconds")})
    orig = T.search

    def search_logged(region, *a, **k):
        cur.append(region)
        return orig(region, *a, **{**k, "on_fit": on_fit})
    TE.T.search = search_logged
    try:
        an = TE.analyse(V0, F0, vis, None, ("visible", "cull", "pay"))
    finally:
        TE.T.search = orig
    split = split_partial(an, gate_fits) if partial else []
    t_an = time.perf_counter() - t0
    e_in = edge_stats(F0)
    doc: dict[str, Any] = {"schema": "fymesher.characters/1", "input": inp.name, "faces_in": int(len(F0)),
                           "purpose": purpose, "edges_in": e_in, "analyse_seconds": round(t_an, 2),
                           "template_fits": fits, "partial_split": split, "terms": TE.program_view(an), "levels": []}
    for t in doc["terms"]:
        if t["family"] == "template":
            t["params"] = {k: v for k, v in t["params"].items() if k not in ("V_hi", "keep_q")}
    tts = template_terms(an)
    doc["template_accepted"] = [ft.params["template"] for _, ft in tts]
    for b in levels:
        name = TE.level_name(b)
        t1 = time.perf_counter()
        lv = TE.emit_level(an, b, out, name, cli, 600, ("visible", "cull", "pay"))
        row: dict[str, Any] = {"level": name, "tris": lv["tris"], "program_tris": lv["program_tris"],
                               "residual": lv["residual"], "per_region": lv["per_region"],
                               "seconds_engine": round(time.perf_counter() - t1, 2)}
        if lv["obj"]:
            Vl, Fl = LM.read_poly_obj(out / lv["obj"])
            row["edges_out"] = edge_stats(Fl)
            row["watertight_ok"] = watertight_ok(e_in, row["edges_out"])
        lvl = T.Level.for_budget(b, an["area"], an["diag"], name)
        for r, ft in tts:
            em = TT.TemplateTerm().emit(ft.params, lvl, purpose=purpose)
            emitted = any(p["emitted"] and "template" in p["families"] for p in lv["per_region"]
                          if p["component"] == r["component"])
            tr: dict[str, Any] = {"template": ft.params["template"], "plan": em.info["plan"],
                                  "emitted_by_engine": emitted, "tris": int(len(em.F)), "quads": int(len(em.quads)),
                                  "dropped": em.dropped, "reduce": em.info.get("reduce"), "cc": em.info.get("cc"),
                                  "guides_loops": len(em.loops), "guides_strokes": len(em.strokes)}
            if len(em.quads):
                save_poly(out / f"level_{name}_quads.obj", em.V, em.quads)
                tr["loops_kept"] = LM.count_feature_loops(em.V, em.quads, em.features)
            else:
                tr["loops_kept"] = {f["name"]: 0 for f in em.features if f["closed"]}
            tr["features"] = [{"name": f["name"], "rank": f["rank"], "closed": f["closed"],
                               "centre": [round(x, 6) for x in f["centre"]], "radius": round(f["radius"], 6)}
                              for f in em.features]
            ff = r.get("full_faces", r["faces"])
            unexpl = float(1.0 - r["explained_faces"][ff].mean()) if len(ff) else 0.0
            tr["region_unexplained_face_share"] = round(unexpl, 4)
            if join and unexpl > 0.02:
                bud = int(b) if b is not None else max(500, 2 * int(em.info["plan"]["target"]))
                reduce_after = em.info["plan"]["kind"] == "reduce"
                em_j = TT.TemplateTerm().emit(ft.params, lvl, purpose=purpose, force_lod=0) if reduce_after else em
                j = join_region(r, ft, em_j, bud, cli, work)
                if j.get("joined") and j["V"] is not None:
                    e_reg = edge_stats(r.get("full_region", r["region"]).F)
                    j["edges_before_seal"] = edge_stats(j["faces"])
                    j["faces"], j["seal"] = seal_new_holes(j["V"], list(j["faces"]), e_reg["boundary_loops"])
                    if reduce_after and cli is not None:
                        # the level is below the coarsest template LOD: reduce the joined (sealed) mesh as a whole,
                        # with the template's loop-rank controls (feature vertices found by exact position)
                        Vj = np.asarray(j["V"], float)
                        Fj = np.asarray([t for f in j["faces"] for t in ([f] if len(f) == 3 else
                                         [[f[0], f[1], f[2]], [f[0], f[2], f[3]]])], np.int64)
                        from scipy.spatial import cKDTree
                        tree = cKDTree(Vj)
                        feats = []
                        for f in em_j.features:
                            d, ids = tree.query(np.asarray(f["points"], float))
                            rp = np.asarray(f.get("ring_points") or np.zeros((0, 3)), float).reshape(-1, 3)
                            dr, rid = tree.query(rp) if len(rp) else (np.zeros(0), np.zeros(0, int))
                            ring = [int(i) for i in rid] if len(rp) and float(np.max(dr)) < 1e-9 else []
                            feats.append({**f, "ids": [int(i) for i, dd in zip(ids, d) if dd < 1e-9], "ring": ring,
                                          "ring_points": rp})
                        ctl = TT.reduction_controls(Fj, feats, purpose)
                        Vr, Fr, rep = TT.reduce_with_cli(Vj, Fj, bud, ctl, cli)
                        j["reduced"] = {"target": bud, "faces_out": int(len(Fr)), "controls_edges": len(ctl["edge_cost"]),
                                        "inf_edges": sum(1 for e in ctl["edge_cost"] if e[2] == "inf"),
                                        "protected_rings": len(ctl.get("protected_curves", [])),
                                        "rings_kept": {f["name"]: TT.ring_kept(Vr, Fr, f["ring_points"], f["closed"])
                                                       for f in feats if f["closed"] and len(f["ring"]) >= 3}}
                        j["V"], j["faces"] = Vr, [list(map(int, f)) for f in Fr]
                    others = [rr for rr in an["regions"] if rr["component"] != r["component"]]
                    if others:
                        j["note"] = f"{len(others)} other region(s) not part of the joined file"
                    save_poly(out / f"level_{name}_joined.obj", j["V"], j["faces"])
                    j["edges_out"] = edge_stats(j["faces"])
                    j["edges_in_region"] = e_reg
                    j["watertight_ok"] = watertight_ok(j["edges_in_region"], j["edges_out"])
                    nq = sum(1 for f in j["faces"] if len(f) == 4)
                    j["quad_share"] = round(nq / max(1, len(j["faces"])), 4)
                    j["tris_equiv"] = int(sum(len(f) - 2 for f in j["faces"]))
                    j["loops_kept"] = LM.count_feature_loops(j["V"], j["faces"], em_j.features)
                j.pop("V", None)
                j.pop("faces", None)
                tr["join"] = j
            row.setdefault("template", []).append(tr)
        row["seconds"] = round(time.perf_counter() - t1, 2)
        doc["levels"].append(row)
    doc["seconds"] = round(time.perf_counter() - t0, 2)
    (out / "characters.json").write_text(json.dumps(doc, indent=1, sort_keys=True, default=float) + "\n")
    return doc


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--in", dest="inp", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--levels", default="min,2000,8000")
    ap.add_argument("--purpose", choices=TT.PURPOSES, default="general")
    ap.add_argument("--fymesher", type=Path, default=None)
    ap.add_argument("--no-join", action="store_true")
    ap.add_argument("--no-vis", action="store_true")
    ap.add_argument("--no-partial", action="store_true", help="no partial-coverage split (the FS1 engine as is)")
    ap.add_argument("--templates", default=None, help="comma list of template ids (default: the animation templates)")
    a = ap.parse_args(argv)
    import terms_engine as TE
    if not a.inp.is_file():
        print(f"error: input not found: {a.inp}", file=sys.stderr)
        return 2
    cli = a.fymesher or TT.find_cli()
    if cli is not None:
        import os
        os.environ["FYMESHER_BIN"] = str(cli)
    doc = run(a.inp, a.out, TE.parse_levels(a.levels), a.purpose, cli, not a.no_join,
              tuple(x for x in a.templates.split(",") if x) if a.templates else None, not a.no_vis, not a.no_partial)
    print(json.dumps({"template_accepted": doc["template_accepted"], "levels": [[lv["level"], lv["tris"]]
                                                                              for lv in doc["levels"]],
                      "seconds": doc["seconds"]}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
