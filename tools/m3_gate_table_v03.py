#!/usr/bin/env python3
"""M3B gate table v03 (rework-1; v01/v02 kept): reads a tools/m3b_gate_v02.sh run dir. Per prop / LOD / arm (rb = route B
guarded, rbraw = route B alone, ra = route A, ref_VC / ref_VC005 = the project's voxel + COLLAPSE lane): tris, quads, which route
the rb LOD came from, the project's integrity gate, Hausdorff and means (fymesher dist to the cleaned HIGH), the project's scorer: S1 IoU,
sharp-edge recall (b_recall), normal error (a1_flt_mean_deg), SSIM (c_ssim_flt). Verdicts: (1) vs the project's reference with the
wording "passes ref - 0.01" for IoU (the project's eligibility rule), (2) the brief's held-out target: rb at or above route A on
Hausdorff (<=) and IoU (>=). Writes <run>/gate_table_v03.md and .json. usage: m3_gate_table_v03.py RUN"""
import glob, json, os, sys

BUD = {"barrel": (508, 380, 124), "crate": (264, 188, 96), "cooler": (598, 390, 180), "shotgun": (3200, 1600, 500),
       "cult_altar": (214, 144, 68), "food_cart": (793, 519, 235)}
SET = {"barrel": "DEV", "crate": "DEV", "cooler": "HELD-OUT", "shotgun": "HELD-OUT", "cult_altar": "HELD-OUT", "food_cart": "HELD-OUT"}
ARMS = ("rb", "rbraw", "ra")


def jload(p):
    try:
        return json.load(open(p))
    except Exception:
        return None


def kgate(d, tag):
    g = jload(os.path.join(d, "kgate_%s" % tag, "gate.json"))
    if g is None:
        return {"ok": None, "fails": ["no gate.json"], "stats": {}}
    return g


def f3(x, n=3):
    return "-" if x is None else ("%.*f" % (n, x))


def main():
    run = sys.argv[1]
    rows = []
    for d in sorted(glob.glob(os.path.join(run, "*"))):
        p = os.path.basename(d)
        if p not in BUD:
            continue
        score = jload(os.path.join(d, "score_sys_v01.json")) or jload(os.path.join(d, "score_v01.json")) or {"items": {}}
        items = score.get("items", {})
        arms = []
        for arm in ARMS:
            rep = jload(os.path.join(d, arm, "quad_report.json"))
            rbr = jload(os.path.join(d, arm, "route_b_report.json"))
            for L in range(3):
                lr = rep["report"]["lods"][L] if rep and L < len(rep["report"]["lods"]) else None
                ch = rbr["lods"][L] if rbr and L < len(rbr["lods"]) else None
                arms.append((arm, L, "%s_lod%d_v01" % (arm, L), lr, items.get("fy_%s_L%d" % (arm, L)), ch))
        for r in sorted(glob.glob(os.path.join(d, "ref", "*.glb"))):
            name = os.path.basename(r)[:-4]
            arms.append(("ref_" + name[:-3], int(name[-1]), "ref_" + name, None, items.get("ref_" + name), None))
        for arm, L, tag, lr, sc, ch in arms:
            dist = jload(os.path.join(d, "dist_%s.json" % tag))
            g = kgate(d, tag)
            x = dist["distance"] if dist else None
            src = None
            if ch:
                src = ch.get("chosen")
                runs = ch.get("runs") or []
                if runs:
                    r0 = runs[-1]
                    src += " (layout x%s, forced %.0f %%, fits %s)" % (r0.get("layout_scale_rel"), 100 * (r0.get("layout") or {}).get("forced_area_share", 0), r0.get("quant_fits_budget"))
            rows.append({"prop": p, "set": SET[p], "arm": arm, "lod": L, "budget": BUD[p][L],
                         "tris": lr["tris"] if lr else (dist["candidate_faces"] if dist else None),
                         "quad_share": round(lr["quad_share"], 3) if lr else None, "tri_fallback": lr["tri_fallback"] if lr else None,
                         "route": src,
                         "kgate_ok": g.get("ok"), "kgate_fails": g.get("fails"), "backface": (g.get("stats") or {}).get("backface_share"),
                         "haus_mm": round(1000 * x["hausdorff"], 2) if x else None,
                         "mean_r2c_mm": round(1000 * x["ref_to_cand"]["mean"], 3) if x else None,
                         "mean_c2r_mm": round(1000 * x["cand_to_ref"]["mean"], 3) if x else None,
                         "iou_mean": sc.get("s1_iou_mean") if sc else None, "iou_min": sc.get("s1_iou_min") if sc else None,
                         "sharp_recall": sc.get("b_recall") if sc else None, "normal_err_deg": sc.get("a1_flt_mean_deg") if sc else None,
                         "ssim": sc.get("c_ssim_flt") if sc else None})
    out = ["| set | prop | LOD | arm | tris / budget | quads | rb LOD from | game gate | Hausdorff mm | mean mm (H->L / L->H) | S1 IoU mean / min | sharp recall | normal err deg | SSIM |",
           "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        kg = "ok" if r["kgate_ok"] else ("FAIL " + ",".join(r["kgate_fails"] or []))
        q = "-" if r["quad_share"] is None else "%.3f%s" % (r["quad_share"], " (fallback)" if r["tri_fallback"] else "")
        out.append("| %s | %s | %d | %s | %s / %d | %s | %s | %s | %s | %s / %s | %s / %s | %s | %s | %s |" % (
            r["set"], r["prop"], r["lod"], r["arm"], r["tris"], r["budget"], q, r["route"] or "-", kg, r["haus_mm"], r["mean_r2c_mm"], r["mean_c2r_mm"],
            r["iou_mean"], r["iou_min"], f3(r["sharp_recall"]), f3(r["normal_err_deg"], 1), f3(r["ssim"])))
    verdicts = []
    for p in BUD:
        for L in range(3):
            refname = "ref_VC005" if (p == "shotgun" and L < 2) else "ref_VC"
            get = lambda a: next((r for r in rows if r["prop"] == p and r["lod"] == L and r["arm"] == a), None)
            ref, ra = get(refname), get("ra")
            for arm in ("rb", "rbraw"):
                f = get(arm)
                if f is None:
                    continue
                v = {"set": SET[p], "prop": p, "lod": L, "arm": arm, "route": f["route"],
                     "game_props_gate": bool(f["kgate_ok"]), "budget": f["tris"] is not None and f["tris"] <= 1.02 * f["budget"],
                     "quads_09": f["quad_share"] is not None and f["quad_share"] >= 0.9}
                if ref:
                    v["haus_le_ref"] = f["haus_mm"] is not None and ref["haus_mm"] is not None and f["haus_mm"] <= ref["haus_mm"]
                    v["iou_passes_ref_minus_001"] = f["iou_mean"] is not None and ref["iou_mean"] is not None and f["iou_mean"] >= ref["iou_mean"] - 0.01
                    v["ref"] = (refname, ref["haus_mm"], ref["iou_mean"])
                if ra:
                    v["haus_le_route_a"] = f["haus_mm"] is not None and ra["haus_mm"] is not None and f["haus_mm"] <= ra["haus_mm"]
                    v["iou_ge_route_a"] = f["iou_mean"] is not None and ra["iou_mean"] is not None and f["iou_mean"] >= ra["iou_mean"]
                    v["route_a"] = (ra["haus_mm"], ra["iou_mean"])
                v["values"] = (f["haus_mm"], f["iou_mean"])
                verdicts.append(v)
    pf = lambda b: "-" if b is None else ("PASS" if b else "FAIL")
    out += ["", "| set | prop | LOD | arm | rb LOD from | quads >= 0.9 | game gate | budget | Hausdorff <= game ref | IoU passes ref - 0.01 | Hausdorff <= route A | IoU >= route A | (Haus mm, IoU) arm / game ref / route A |",
            "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for v in verdicts:
        out.append("| %s | %s | %d | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s / %s / %s |" % (
            v["set"], v["prop"], v["lod"], v["arm"], v["route"] or "-", pf(v["quads_09"]), pf(v["game_props_gate"]), pf(v["budget"]),
            pf(v.get("haus_le_ref")), pf(v.get("iou_passes_ref_minus_001")), pf(v.get("haus_le_route_a")), pf(v.get("iou_ge_route_a")),
            v["values"], v.get("ref", ("-",))[1:], v.get("route_a")))
    open(os.path.join(run, "gate_table_v03.md"), "w").write("\n".join(out) + "\n")
    json.dump({"rows": rows, "verdicts": verdicts}, open(os.path.join(run, "gate_table_v03.json"), "w"), indent=1)
    print("\n".join(out))


if __name__ == "__main__":
    main()
