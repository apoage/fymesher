"""M3 gate table from a tools/m3_gate_v01.sh run directory: per prop and LOD, both fymesher modes and the project's voxel +
COLLAPSE lane (VC; the shotgun also VC005 = the 0.5 % ladder rung). Columns: triangles vs budget, quad share, the project's
integrity gate (c0 rules + back-face share), dense distance to the cleaned HIGH (Hausdorff, mean both ways), the project's S1
IoU (mean / min). Writes <run>/gate_table_v02.md and .json.
python3 -I m3_gate_table_v02.py <run dir>"""
import glob
import json
import os
import sys

BUD = {"barrel": (508, 380, 124), "crate": (264, 188, 96), "cooler": (598, 390, 180), "shotgun": (3200, 1600, 500)}


def passes_quads(mode, f):
    """M3R2 MUST-1: fy_quad passes only at quad_share >= 1.0 and no flagged fallback; quad-dominant needs >= 0.9."""
    share = f["quad_share"] or 0
    if mode == "fy_quad":
        return share >= 1.0 and not f["tri_fallback"]
    return share >= 0.9


def jload(p):
    try:
        return json.load(open(p))
    except (OSError, ValueError):
        return None


def kgate(d, tag):
    g = jload(os.path.join(d, "kgate_%s" % tag, "gate.json"))
    if g is None:
        lines = open(os.path.join(d, "kgate_%s.log" % tag)).read().splitlines() if os.path.exists(os.path.join(d, "kgate_%s.log" % tag)) else []
        return {"ok": None, "fails": ["no gate.json"], "backface_share": None, "log": lines[-1:] }
    return g


def main():
    run = sys.argv[1]
    rows = []
    for d in sorted(glob.glob(os.path.join(run, "*"))):
        p = os.path.basename(d)
        if p not in BUD:
            continue
        # score_sys_v01.json: a re-score with the system python3 when the chain's env crashed in the project's scorer (cooler)
        score = jload(os.path.join(d, "score_sys_v01.json")) or jload(os.path.join(d, "score_v01.json")) or {"items": {}}
        items = score.get("items", {})
        arms = []
        for mode in ("quad-dominant", "quad"):
            rep = jload(os.path.join(d, mode, "quad_report.json"))
            for L in range(3):
                tag = "%s_lod%d_v01" % (mode, L)
                lr = rep["report"]["lods"][L] if rep and L < len(rep["report"]["lods"]) else None
                arms.append(("fy_" + mode, L, tag, lr, items.get("fy_%s_L%d" % (mode, L))))
        for r in sorted(glob.glob(os.path.join(d, "ref", "*.glb"))):
            name = os.path.basename(r)[:-4]
            L = int(name[-1])
            arms.append(("ref_" + name[:-3], L, "ref_" + name, None, items.get("ref_" + name)))
        for arm, L, tag, lr, sc in arms:
            dist = jload(os.path.join(d, "dist_%s.json" % tag))
            g = kgate(d, tag)
            x = dist["distance"] if dist else None
            row = {"prop": p, "arm": arm, "lod": L, "budget": BUD[p][L],
                   "tris": lr["tris"] if lr else (dist["candidate_faces"] if dist else None),
                   "quad_share": round(lr["quad_share"], 3) if lr else None,
                   "tri_fallback": lr["tri_fallback"] if lr else None,
                   "inverted_vs_high": lr["flipped_vs_high"] if lr else None,
                   "kgate_ok": g.get("ok"), "kgate_fails": g.get("fails"), "backface": (g.get("stats") or {}).get("backface_share", g.get("backface_share")),
                   "haus_mm": round(1000 * x["hausdorff"], 2) if x else None,
                   "mean_r2c_mm": round(1000 * x["ref_to_cand"]["mean"], 3) if x else None,
                   "mean_c2r_mm": round(1000 * x["cand_to_ref"]["mean"], 3) if x else None,
                   "iou_mean": sc.get("s1_iou_mean") if sc else None, "iou_min": sc.get("s1_iou_min") if sc else None}
            rows.append(row)
    # verdicts per (prop, lod, fymesher arm) against the reference arm (VC; shotgun LOD0/1: VC005)
    out = ["| prop | LOD | arm | tris / budget | quads | game gate (c0, back-face) | Hausdorff mm | mean mm (HIGH->LOD / LOD->HIGH) | S1 IoU mean / min |",
           "|---|---|---|---|---|---|---|---|---|"]
    verdicts = []
    for r in rows:
        kg = "ok" if r["kgate_ok"] else ("FAIL " + ",".join(r["kgate_fails"] or []))
        bf = "%.4f" % r["backface"] if r["backface"] is not None else "-"
        q = "-" if r["quad_share"] is None else "%.3f%s" % (r["quad_share"], " (fallback)" if r["tri_fallback"] else "")
        out.append("| %s | %d | %s | %s / %d | %s | %s, %s | %s | %s / %s | %s / %s |" % (
            r["prop"], r["lod"], r["arm"], r["tris"], r["budget"], q, kg, bf, r["haus_mm"], r["mean_r2c_mm"], r["mean_c2r_mm"],
            r["iou_mean"], r["iou_min"]))
    for p in BUD:
        for L in range(3):
            refname = "ref_VC005" if (p == "shotgun" and L < 2) else "ref_VC"
            ref = next((r for r in rows if r["prop"] == p and r["lod"] == L and r["arm"] == refname), None)
            for mode in ("fy_quad-dominant", "fy_quad"):
                f = next((r for r in rows if r["prop"] == p and r["lod"] == L and r["arm"] == mode), None)
                if f is None or ref is None:
                    continue
                v = {"prop": p, "lod": L, "arm": mode, "ref": refname,
                     "quads": passes_quads(mode, f),
                     "quads_value": f["quad_share"], "flagged_fallback": f["tri_fallback"],
                     "game_props_gate": bool(f["kgate_ok"]),
                     "hausdorff": f["haus_mm"] is not None and ref["haus_mm"] is not None and f["haus_mm"] <= ref["haus_mm"],
                     "haus_mm": (f["haus_mm"], ref["haus_mm"]),
                     "iou": f["iou_mean"] is not None and ref["iou_mean"] is not None and f["iou_mean"] >= ref["iou_mean"] - 0.01,
                     "iou_mean": (f["iou_mean"], ref["iou_mean"]),
                     "budget": f["tris"] is not None and f["tris"] <= 1.02 * f["budget"]}
                verdicts.append(v)
    out.append("")
    out.append("| prop | LOD | arm (vs ref) | quads | game gate | Hausdorff <= ref (mm) | IoU >= ref - 0.01 | budget <= 1.02x |")
    out.append("|---|---|---|---|---|---|---|---|")
    pf = lambda b: "PASS" if b else "FAIL"
    for v in verdicts:
        out.append("| %s | %d | %s (vs %s) | %s %s%s | %s | %s %s / %s | %s %s / %s | %s |" % (
            v["prop"], v["lod"], v["arm"], v["ref"], pf(v["quads"]), v["quads_value"], " flagged" if v["flagged_fallback"] else "",
            pf(v["game_props_gate"]), pf(v["hausdorff"]), v["haus_mm"][0], v["haus_mm"][1], pf(v["iou"]), v["iou_mean"][0], v["iou_mean"][1],
            pf(v["budget"])))
    open(os.path.join(run, "gate_table_v02.md"), "w").write("\n".join(out) + "\n")
    json.dump({"rows": rows, "verdicts": verdicts}, open(os.path.join(run, "gate_table_v02.json"), "w"), indent=1)
    print("\n".join(out))


if __name__ == "__main__":
    main()
