"""FYM-RT6 evaluation of `route.py --purpose low_poly` against the default (static_prop).

Subcommands:
  identity  main's route.py (a copy given by --main-route) vs this route.py with the default purpose, over every
            stored cell (v1 LOMO trees, v2 tree fitted on v1 only) in 3 modes (diverse k3, rank k3, static):
            route.json compared with `purpose` / `seconds_total` / work paths removed.
  stored    replay low_poly vs default on the stored cells (no meshes: M2 cannot be measured there and is reported
            as not measured): picks changed, the picked rows' silhouette IoU min / contour px at --screen-px /
            mean_vis, the best stored Blender row of the cell, and the cells where the overlap guard
            (components_out) decides.
  live      run the real router (CLI) for default and low_poly on given models x budgets and measure M2 of both picks.
  table     markdown tables from the stored / live JSON.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import shutil
import statistics
import sys
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import evaluate as ev  # noqa: E402
import fit_tree  # noqa: E402
import purpose as P  # noqa: E402
import route  # noqa: E402

CELLS = {"v1": HERE / "data" / "cells_v1.json", "v2": HERE / "data" / "cells_v2_34arms.json"}
OVERLAP_GUARD = ("components_out",)


def load_cells() -> dict[str, list[dict[str, Any]]]:
    return {k: json.loads(p.read_text())["cells"] for k, p in CELLS.items()}


def trees_for(cells: Mapping[str, Sequence[Mapping[str, Any]]]):
    v1 = cells["v1"]
    t2 = fit_tree.fit(v1, forbid_models=sorted(set(ev.MODELS_V2) | {c["model"] for c in cells["v2"]}))
    lomo: dict[str, Any] = {}

    def tree(setn: str, model: str):
        if setn == "v2":
            return t2
        if model not in lomo:
            lomo[model] = fit_tree.fit_holdout(v1, model)
        return lomo[model]
    return tree


def tier(cell: Mapping[str, Any], cells: Sequence[Mapping[str, Any]]) -> str:
    bs = sorted(int(c["budget"]) for c in cells if c["model"] == cell["model"])
    return ("low", "mid", "high")[bs.index(int(cell["budget"]))]


# ---------------------------------------------------------------- identity
def cmd_identity(main_route: Path, work: Path) -> dict[str, Any]:
    spec = importlib.util.spec_from_file_location("_route_main", main_route)
    old = importlib.util.module_from_spec(spec)  # type: ignore[arg-type]
    spec.loader.exec_module(old)  # type: ignore[union-attr]
    cells = load_cells()
    tree = trees_for(cells)
    shutil.rmtree(work, ignore_errors=True)

    def norm(d: Mapping[str, Any], base: Path) -> dict[str, Any]:
        x = json.loads(json.dumps(d, default=str).replace(str(base), "BASE"))
        x.pop("purpose", None)
        x.pop("seconds_total", None)
        return x
    n, same, diffs = 0, 0, []
    for setn, cs in cells.items():
        for c in cs:
            m, b = c["model"], int(c["budget"])
            for mode, kw in (("diverse", dict(arbiter=True, pick="diverse")), ("rank", dict(arbiter=True, pick="rank")),
                             ("static", dict(arbiter=False, pick="diverse"))):
                docs = []
                for tag, mod in (("main", old), ("branch", route)):
                    base = work / tag / f"{setn}_{m}_{b}_{mode}"
                    base.mkdir(parents=True)
                    inp = base / "input.obj"
                    inp.write_text("#\n")
                    d = mod.route(inp, b, base / "out", backend=ev.StoredCellBackend(c, base / "cands"),
                                  tree=tree(setn, m), k=3, tree_path="stored-replay", **kw)
                    docs.append(norm(d, base))
                n += 1
                if docs[0] == docs[1]:
                    same += 1
                else:
                    diffs.append(f"{setn} {m}@{b} {mode}")
    return {"compared": n, "identical": same, "diffs": diffs}


# ---------------------------------------------------------------- stored replay
def pick_metrics(row: Mapping[str, Any] | None, screen_px: int) -> dict[str, Any]:
    if not row:
        return {"sil_iou_min": None, "contour_px": None, "mean_vis": None, "tris_out": None}
    return {"sil_iou_min": row.get("sil_iou_min"),
            "contour_px": P.contour_px_at_screen(row.get("sil_contour_px_max"), screen_px),
            "mean_vis": row.get("mean_vis"), "tris_out": row.get("tris_out")}


def best_blender_row(arms: Mapping[str, Mapping[str, Any]], budget: int) -> tuple[str | None, Mapping[str, Any] | None]:
    a, _ = ev.best_blender(arms, budget)
    return a, (arms.get(a) if a else None)


def overlap_decides(doc: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Candidates whose ONLY failed guards are the overlap guard (components_out, comparative or input-anchored)."""
    out = []
    for c in doc["candidates"]:
        g = c.get("guard_reasons") or []
        if g and all(r.startswith("components_out") for r in g):
            out.append({"arm": c["arm"], "reasons": g, "sil_iou_min": (c.get("metrics") or {}).get("sil_iou_min"),
                        "mean_vis": (c.get("metrics") or {}).get("mean_vis")})
    return out


def cmd_stored(work: Path, screen_px: int) -> dict[str, Any]:
    cells = load_cells()
    tree = trees_for(cells)
    shutil.rmtree(work, ignore_errors=True)
    rows = []
    for setn, cs in cells.items():
        for c in cs:
            m, b = c["model"], int(c["budget"])
            docs = {}
            for name, pl in (("default", None), ("low_poly", P.plan(["low_poly"], screen_px))):
                docs[name] = ev.route_on_stored_cell(c, tree(setn, m), work / setn / f"{m}_{b}_{name}", arbiter=True,
                                                     k=3, pick="diverse", purpose_plan=pl, m2=False)
            wd, wl = (docs[n]["winner"] for n in ("default", "low_poly"))
            bl_arm, bl = best_blender_row(c["arms"], b)
            rows.append({
                "set": setn, "model": m, "budget": b, "tier": tier(c, cs),
                "default": wd["arm"] if wd else None, "low_poly": wl["arm"] if wl else None,
                "changed": (wd and wd["arm"]) != (wl and wl["arm"]),
                "m_default": pick_metrics(c["arms"].get(wd["arm"]) if wd else None, screen_px),
                "m_low_poly": pick_metrics(c["arms"].get(wl["arm"]) if wl else None, screen_px),
                "blender_arm": bl_arm, "m_blender": pick_metrics(bl, screen_px),
                "low_poly_keys": [{k: t.get(k) for k in ("measure", "in", "out", "skipped")}
                                  for t in docs["low_poly"]["purpose"]["select"].get("keys", [])],
                "overlap_decides": overlap_decides(docs["low_poly"]),
                "families_tried": {n: docs[n]["families_tried"] for n in docs},
                "arm_runs": {n: len([x for x in docs[n]["candidates"] if x["status"] != "skipped_time_cap"])
                             for n in docs},
            })
    return {"screen_px": screen_px, "rows": rows}


# ---------------------------------------------------------------- live
def cmd_live(fymesher: str, models: Sequence[str], budgets: Sequence[int], work: Path, screen_px: int,
             cache: Path, purposes: Sequence[str] = ("default", "low_poly")) -> dict[str, Any]:
    tree = json.loads(route.DEFAULT_TREE.read_text())
    out_rows = []
    res_path = work / "live.json"
    done = json.loads(res_path.read_text())["rows"] if res_path.is_file() else []
    out_rows.extend(done)
    have = {(r["model"], r["budget"]) for r in done}
    pairs = [(m, int(b)) for m in models for b in budgets]
    for m, b in pairs:
        mesh = cache / ev.ALL_MODELS[m]
        if True:
            if (m, b) in have:
                continue
            rec: dict[str, Any] = {"model": m, "budget": b}
            for name in purposes:
                od = work / f"{m}_{b}_{name}"
                shutil.rmtree(od, ignore_errors=True)
                be = route.CliBackend(fymesher, od / "work")
                pl = None if name == "default" else P.plan([name], screen_px)
                t0 = time.monotonic()
                doc = route.route(mesh, b, od, backend=be, tree=tree, k=3, purpose_plan=pl, m2=True,
                                  tree_path="recipes/tree/router_v1.json")
                w = doc["winner"]
                rec[name] = {
                    "status": doc["status"], "arm": w and w["arm"], "mesh": w and w["mesh"],
                    "metrics": pick_metrics(next((c["metrics"] for c in doc["candidates"] if w and c["arm"] == w["arm"]),
                                                 None), screen_px),
                    "seconds": round(time.monotonic() - t0, 1),
                    "select": doc["purpose"]["select"],
                    "overlap_decides": overlap_decides(doc),
                    "candidates": [{"arm": c["arm"], "family": c["family"], "guard_reasons": c["guard_reasons"],
                                    "metrics": {k: (c.get("metrics") or {}).get(k) for k in
                                                ("mean_vis", "sil_iou_min", "sil_contour_px_max", "tris_out")}}
                                   for c in doc["candidates"]],
                }
                if w:  # M2 of the winning candidate file (the same bytes as routed.*; cached when select measured it)
                    wrow = next(c for c in doc["candidates"] if c["arm"] == w["arm"] and c.get("candidate_path"))
                    rec[name]["m2"] = P.m2_free_share(wrow["candidate_path"], screen_px)
            rec["changed"] = (rec["default"]["arm"] != rec["low_poly"]["arm"])
            out_rows.append(rec)
            res_path.write_text(json.dumps({"screen_px": screen_px, "rows": out_rows}, indent=1, default=str))
            print(json.dumps({"model": m, "budget": b, "default": rec["default"]["arm"], "low_poly": rec["low_poly"]["arm"],
                              "m2": [rec[n].get("m2", {}).get("value") for n in purposes]}), flush=True)
    return {"screen_px": screen_px, "rows": out_rows}


# ---------------------------------------------------------------- tables
def _f(x: Any, d: int = 3) -> str:
    if x is None:
        return "-"
    if isinstance(x, float):
        return f"{x:.{d}g}" if abs(x) < 0.01 else f"{x:.{d}f}"
    return str(x)


def _med(v: list[float]) -> float | None:
    v = [x for x in v if x is not None]
    return statistics.median(v) if v else None


def stored_tables(doc: Mapping[str, Any]) -> str:
    rows = doc["rows"]
    sp = doc["screen_px"]
    out = [f"Stored replay (diverse k=3, second try closest; v1 LOMO trees, v2 tree fitted on v1 only; --screen-px {sp}; "
           "M2 not measurable on stored rows)", "",
           "| set | tier | cells | picks changed | both pass | IoU min better / worse (by > 0.01) | contour px better / worse "
           "(by > 1 px) | mean_vis worse (by > 3 %) | median mean_vis ratio low_poly / default |",
           "|---|---|---:|---:|---:|---|---|---:|---:|"]
    for setn in ("v1", "v2"):
        for t in ("low", "mid", "high", "all"):
            rs = [r for r in rows if r["set"] == setn and (t == "all" or r["tier"] == t)]
            ch = [r for r in rs if r["changed"]]
            both = [r for r in ch if r["default"] and r["low_poly"]]
            iou_b = sum(1 for r in both if r["m_low_poly"]["sil_iou_min"] > r["m_default"]["sil_iou_min"] + 0.01)
            iou_w = sum(1 for r in both if r["m_low_poly"]["sil_iou_min"] < r["m_default"]["sil_iou_min"] - 0.01)
            px_b = sum(1 for r in both if r["m_low_poly"]["contour_px"] < r["m_default"]["contour_px"] - 1)
            px_w = sum(1 for r in both if r["m_low_poly"]["contour_px"] > r["m_default"]["contour_px"] + 1)
            mv_w = sum(1 for r in both if r["m_low_poly"]["mean_vis"] > 1.03 * r["m_default"]["mean_vis"])
            ratio = _med([r["m_low_poly"]["mean_vis"] / r["m_default"]["mean_vis"] for r in both])
            npass = sum(1 for r in rs if r["low_poly"]), sum(1 for r in rs if r["default"])
            out.append(f"| {setn} | {t} | {len(rs)} | {len(ch)} | low_poly {npass[0]} / default {npass[1]} | "
                       f"{iou_b} / {iou_w} | {px_b} / {px_w} | {mv_w} | {_f(ratio)} |")
    out += ["", "Changed picks (low tier = the lowest stored budget of each model; Blender = best stored Blender row "
            "of the cell at the same budget):", "",
            "| set | cell | default pick | low_poly pick | IoU min d / lp / Bl | contour px @%d d / lp / Bl | "
            "mean_vis d / lp / Bl |" % sp, "|---|---|---|---|---|---|---|"]
    for r in rows:
        if not r["changed"]:
            continue
        d, l, bl = r["m_default"], r["m_low_poly"], r["m_blender"]
        out.append(f"| {r['set']} | {r['model']}@{r['budget']} ({r['tier']}) | {ev._short_arm(r['default'])} | "
                   f"{ev._short_arm(r['low_poly'])} | {_f(d['sil_iou_min'])} / {_f(l['sil_iou_min'])} / "
                   f"{_f(bl['sil_iou_min'])} | {_f(d['contour_px'], 2)} / {_f(l['contour_px'], 2)} / "
                   f"{_f(bl['contour_px'], 2)} | {_f(d['mean_vis'])} / {_f(l['mean_vis'])} / {_f(bl['mean_vis'])} |")
    ov = [(r, o) for r in rows for o in r["overlap_decides"]]
    out += ["", f"Overlap guard (components_out) is the ONLY failed guard of {len(ov)} low_poly candidate rows in "
            f"{len({(r['set'], r['model'], r['budget']) for r, _ in ov})} cells:", ""]
    for r, o in ov:
        out.append(f"- {r['set']} {r['model']}@{r['budget']}: {o['arm']} ({'; '.join(o['reasons'])}; "
                   f"IoU min {_f(o['sil_iou_min'])}, mean_vis {_f(o['mean_vis'])}; picked: {r['low_poly']})")
    return "\n".join(out)


def live_tables(doc: Mapping[str, Any]) -> str:
    sp = doc["screen_px"]
    out = [f"Live routes (CLI, default tree, diverse k=3; --screen-px {sp}; M2 = silhouette-free triangle share of the "
           "PICKED mesh, 128 directions at --screen-px)", "",
           f"| cell | default pick | low_poly pick | IoU min d / lp | contour px @{sp} d / lp | M2 free share d / lp | "
           "mean_vis d / lp | route s d / lp |", "|---|---|---|---|---|---|---|---|"]
    for r in doc["rows"]:
        d, l = r["default"], r["low_poly"]
        out.append(f"| {r['model']}@{r['budget']}{' *' if r['changed'] else ''} | {ev._short_arm(d['arm'])} | "
                   f"{ev._short_arm(l['arm'])} | {_f(d['metrics']['sil_iou_min'])} / {_f(l['metrics']['sil_iou_min'])} | "
                   f"{_f(d['metrics']['contour_px'], 2)} / {_f(l['metrics']['contour_px'], 2)} | "
                   f"{_f((d.get('m2') or {}).get('value'))} / {_f((l.get('m2') or {}).get('value'))} | "
                   f"{_f(d['metrics']['mean_vis'])} / {_f(l['metrics']['mean_vis'])} | {d['seconds']} / {l['seconds']} |")
    ch = [r for r in doc["rows"] if r["changed"]]
    out.append("")
    out.append(f"{len(ch)} of {len(doc['rows'])} picks changed (* above).")
    return "\n".join(out)


# ---------------------------------------------------------------- contact sheets (numpy software render)
def _load_tris(path: str):
    import numpy as np
    import trimesh
    m = trimesh.load(path, force="mesh", process=False)
    return np.asarray(m.vertices, float), np.asarray(m.faces, np.int64)


def render_view(V, F, *, center, radius, azim_deg: float, elev_deg: float, size: int = 420, wire_px: float = 0.9):
    """Orthographic flat-shaded render with depth-tested wireframe (wire where a pixel lies within `wire_px` of an edge
    of the visible triangle). Returns an (size, size, 3) uint8 array. Pure numpy; per-triangle loop over its bbox."""
    import numpy as np
    az, el = np.radians(azim_deg), np.radians(elev_deg)
    fwd = -np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])
    up0 = np.array([0.0, 0.0, 1.0]) if abs(fwd[2]) < 0.95 else np.array([0.0, 1.0, 0.0])
    right = np.cross(fwd, up0)
    right /= np.linalg.norm(right)
    up = np.cross(right, fwd)
    P = V - center
    scale = (size - 16) / (2.0 * radius)
    xs = P @ right * scale + size / 2
    ys = size / 2 - P @ up * scale
    zs = P @ fwd
    img = np.full((size, size, 3), 246, np.uint8)
    zbuf = np.full((size, size), np.inf)
    shade = np.zeros((size, size))
    wire = np.zeros((size, size), bool)
    light = -fwd * 0.6 + up * 0.5 + right * 0.3
    light /= np.linalg.norm(light)
    for f in F:
        a, b, c = f
        x0, y0, x1, y1, x2, y2 = xs[a], ys[a], xs[b], ys[b], xs[c], ys[c]
        den = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2)
        if abs(den) < 1e-12:
            continue
        i0, i1 = max(int(np.floor(min(x0, x1, x2))), 0), min(int(np.ceil(max(x0, x1, x2))), size - 1)
        j0, j1 = max(int(np.floor(min(y0, y1, y2))), 0), min(int(np.ceil(max(y0, y1, y2))), size - 1)
        if i0 > i1 or j0 > j1:
            continue
        gx, gy = np.meshgrid(np.arange(i0, i1 + 1) + 0.5, np.arange(j0, j1 + 1) + 0.5)
        l0 = ((y1 - y2) * (gx - x2) + (x2 - x1) * (gy - y2)) / den
        l1 = ((y2 - y0) * (gx - x2) + (x0 - x2) * (gy - y2)) / den
        l2 = 1 - l0 - l1
        inside = (l0 >= 0) & (l1 >= 0) & (l2 >= 0)
        if not inside.any():
            continue
        z = l0 * zs[a] + l1 * zs[b] + l2 * zs[c]
        sub = zbuf[j0:j1 + 1, i0:i1 + 1]
        upd = inside & (z < sub)
        if not upd.any():
            continue
        n = np.cross(V[b] - V[a], V[c] - V[a])
        nn = np.linalg.norm(n)
        lam = abs(float(n @ light)) / nn if nn > 0 else 0.0
        # pixel distance to each edge = barycentric x (2 area / edge length)
        area2 = abs(den)
        e = [np.hypot(x1 - x2, y1 - y2), np.hypot(x2 - x0, y2 - y0), np.hypot(x0 - x1, y0 - y1)]
        d = np.minimum(np.minimum(l0 * area2 / max(e[0], 1e-9), l1 * area2 / max(e[1], 1e-9)), l2 * area2 / max(e[2], 1e-9))
        sub[upd] = z[upd]
        shade[j0:j1 + 1, i0:i1 + 1][upd] = 0.25 + 0.75 * lam
        wire[j0:j1 + 1, i0:i1 + 1][upd] = d[upd] < wire_px
    hit = np.isfinite(zbuf)
    base = np.array([150, 170, 200], float)
    img[hit] = np.clip(base[None, :] * shade[hit][:, None] + 40, 0, 255).astype(np.uint8)
    img[hit & wire] = (25, 25, 35)
    return img


def cmd_sheets(live_json: Path, cells: Sequence[str], out_dir: Path, cache: Path) -> list[str]:
    """One sheet per cell `model@budget`: rows = 2 cameras, columns = default pick | low_poly pick; same camera per
    row (framed on the INPUT's bounding sphere)."""
    import numpy as np
    from PIL import Image, ImageDraw
    doc = json.loads(live_json.read_text())
    by = {f"{r['model']}@{r['budget']}": r for r in doc["rows"]}
    out_dir.mkdir(parents=True, exist_ok=True)
    made = []
    for key in cells:
        r = by[key]
        Vin, _ = _load_tris(str(cache / ev.ALL_MODELS[r["model"]]))
        center = (Vin.min(0) + Vin.max(0)) / 2
        radius = float(np.linalg.norm(Vin - center, axis=1).max())
        size, pad, head = 420, 8, 64
        cams = ((35.0, 20.0), (215.0, 25.0))
        sheet = Image.new("RGB", (2 * size + 3 * pad, head + len(cams) * (size + pad) + pad), (255, 255, 255))
        dr = ImageDraw.Draw(sheet)
        for col, name in enumerate(("default", "low_poly")):
            side = r[name]
            if not side.get("mesh"):
                continue
            V, F = _load_tris(side["mesh"])
            m, m2 = side["metrics"], (side.get("m2") or {}).get("value")
            x = pad + col * (size + pad)
            dr.text((x, 4), f"{name}: {ev._short_arm(side['arm'])}  ({len(F)} tris)", fill=(0, 0, 0))
            dr.text((x, 20), f"IoU min {_f(m['sil_iou_min'])}  contour {_f(m['contour_px'], 2)} px@{doc['screen_px']}",
                    fill=(0, 0, 0))
            dr.text((x, 36), f"M2 free {_f(m2)}  mean_vis {_f(m['mean_vis'])}", fill=(0, 0, 0))
            for row, (az, el) in enumerate(cams):
                im = render_view(V, F, center=center, radius=radius, azim_deg=az, elev_deg=el, size=size)
                sheet.paste(Image.fromarray(im), (x, head + row * (size + pad)))
        dr.text((pad, head - 14), f"{key}  (wire over flat shading; same camera per row)", fill=(90, 90, 90))
        p = out_dir / f"sheet_{r['model']}_{r['budget']}.jpg"
        sheet.save(p, quality=88)
        made.append(str(p))
    return made


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    a1 = sub.add_parser("identity")
    a1.add_argument("--main-route", type=Path, required=True,
                    help="main's scripts/router/route.py copied INTO scripts/router/ (it resolves the repo from its path)")
    a1.add_argument("--work", type=Path, required=True)
    a1.add_argument("--json", type=Path)
    a2 = sub.add_parser("stored")
    a2.add_argument("--work", type=Path, required=True)
    a2.add_argument("--screen-px", type=int, default=P.DEFAULT_SCREEN_PX)
    a2.add_argument("--json", type=Path, required=True)
    a3 = sub.add_parser("live")
    a3.add_argument("--fymesher", required=True)
    a3.add_argument("--models", nargs="+", default=[])
    a3.add_argument("--budgets", nargs="+", type=int, default=[])
    a3.add_argument("--cells", nargs="+", default=[], help="model@budget (instead of models x budgets)")
    a3.add_argument("--work", type=Path, required=True)
    a3.add_argument("--cache", type=Path, default=Path.home() / ".cache" / "fymesher-bench")
    a3.add_argument("--screen-px", type=int, default=P.DEFAULT_SCREEN_PX)
    a5 = sub.add_parser("sheets")
    a5.add_argument("--live", type=Path, required=True)
    a5.add_argument("--cells", nargs="+", required=True, help="model@budget")
    a5.add_argument("--out-dir", type=Path, required=True)
    a5.add_argument("--cache", type=Path, default=Path.home() / ".cache" / "fymesher-bench")
    a4 = sub.add_parser("table")
    a4.add_argument("--stored", type=Path)
    a4.add_argument("--live", type=Path, nargs="*", default=[])
    a = ap.parse_args(argv)
    if a.cmd == "identity":
        r = cmd_identity(a.main_route, a.work)
        txt = json.dumps(r)
        if a.json:
            a.json.write_text(txt)
        print(txt)
        return 0 if r["compared"] == r["identical"] else 1
    if a.cmd == "stored":
        r = cmd_stored(a.work, a.screen_px)
        a.json.write_text(json.dumps(r, indent=1, default=str))
        print(stored_tables(r))
        return 0
    if a.cmd == "live":
        a.work.mkdir(parents=True, exist_ok=True)
        if a.cells:
            for c in a.cells:
                m, b = c.rsplit("@", 1)
                cmd_live(a.fymesher, [m], [int(b)], a.work, a.screen_px, a.cache)
        else:
            cmd_live(a.fymesher, a.models, a.budgets, a.work, a.screen_px, a.cache)
        return 0
    if a.cmd == "sheets":
        for p in cmd_sheets(a.live, a.cells, a.out_dir, a.cache):
            print(p)
        return 0
    if a.stored:
        print(stored_tables(json.loads(a.stored.read_text())))
    for p in a.live:
        print()
        print(live_tables(json.loads(p.read_text())))
    return 0


if __name__ == "__main__":
    sys.exit(main())
