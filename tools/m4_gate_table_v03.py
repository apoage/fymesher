#!/usr/bin/env python3
"""M4 gate table v03 (FYMESHER-M4 rework-2): as v02, plus loops released on a LOD (keep_at_lod / lock share: counted as
met, listed), the symmetry gate (applied / skipped + the measured mirror Hausdorff), and the item-1 target line (a guided
barrel arm at LOD2: Hausdorff <= the no-guide arm, S1 IoU >= the no-guide arm - 0.01).
M4 gate table v02 (FYMESHER-M4 rework-1): as v01, plus the cross-field alignment of the run (quad_report.json
guides.field_flow_mean_deg) and the gate line per guided row (ROADMAP §M4, lead decision 2026-12-03): every exact loop
exists, cross-field mean < 5 deg, quad-edge (flow) mean < 10 deg, mirror-identical when the guides are symmetric.
Reads a tools/m4_gate_v02.sh run dir. Per prop / arm / LOD: tris, quad share, topology (non-manifold,
boundary), the project's integrity gate, Hausdorff + means to the cleaned HIGH (fymesher dist), the project's S1 IoU (if scored), and the
guide checks of the prop's guide file (gcheck_<arm>_L<k>.json): exact loops existing, extra loops existing, mean / p95
flow-stroke alignment, mirror identity. the project's VC refs as extra rows. Writes <run>/gate_table_v02.md + .json.
usage: m4_gate_table_v03.py RUN"""
import glob, json, os, sys

BUD = {"barrel": (508, 380, 124), "shambler": (5000, 2000, 1000)}


def jload(p):
    try:
        return json.load(open(p))
    except Exception:
        return None


def main():
    run = sys.argv[1]
    rows = []
    for d in sorted(glob.glob(os.path.join(run, "*"))):
        p = os.path.basename(d)
        if p not in BUD:
            continue
        sc = (jload(os.path.join(d, "score_v01.json")) or {}).get("items", {})
        arms = sorted({os.path.basename(x)[:-5] for x in glob.glob(os.path.join(d, "*.json")) if os.path.isdir(x[:-5])})
        for arm in arms:
            rep = jload(os.path.join(d, arm, "quad_report.json"))
            for L in range(3):
                lr = rep["report"]["lods"][L] if rep and L < len(rep["report"]["lods"]) else None
                tag = "%s_lod%d_v01" % (arm, L)
                dist = jload(os.path.join(d, "dist_%s.json" % tag))
                g = jload(os.path.join(d, "kgate_%s" % tag, "gate.json")) or {"ok": None, "fails": ["no gate.json"]}
                c = (jload(os.path.join(d, "gcheck_%s_L%d.json" % (arm, L))) or {}).get("check") or {}
                x = dist["distance"] if dist else None
                s = sc.get("fy_%s_L%d" % (arm, L)) or {}
                gr = (rep or {}).get("report", {}).get("guides") or {}
                ch = lr["check"] if lr else {}
                rows.append({"prop": p, "arm": arm, "lod": L, "budget": BUD[p][L], "tris": lr["tris"] if lr else None,
                             "quad_share": round(lr["quad_share"], 3) if lr else None,
                             "nonmanifold": ch.get("nonmanifold_edges"), "boundary": ch.get("boundary_edges"),
                             "kgate_ok": g.get("ok"), "kgate_fails": g.get("fails"),
                             "haus_mm": round(1000 * x["hausdorff"], 2) if x else None,
                             "mean_r2c_mm": round(1000 * x["ref_to_cand"]["mean"], 3) if x else None,
                             "mean_c2r_mm": round(1000 * x["cand_to_ref"]["mean"], 3) if x else None,
                             "iou_mean": s.get("s1_iou_mean"), "iou_min": s.get("s1_iou_min"),
                             "loops": [(l["id"], l["exists"] or l.get("released", False)) for l in c.get("exact_loops", [])],
                             "released": [l["id"] for l in c.get("exact_loops", []) if l.get("released")],
                             "symgate": gr.get("symmetry_gate"),
                             "loops_all": c.get("exact_loops_all_exist"),
                             "extra": [(l["id"], l["exists"] or l.get("released", False)) for l in c.get("extra_loops", [])],
                             "flow_mean": c.get("flow_mean_deg"), "flow_p95": c.get("flow_p95_deg"),
                             "mirror": (c.get("mirror") or {}).get("identical"),
                             "mirror_dist": (c.get("mirror") or {}).get("max_vertex_dist"),
                             "field_mean": gr.get("field_flow_mean_deg"), "guided": bool(gr),
                             "sym": gr.get("plane") is not None})
        for r in sorted(glob.glob(os.path.join(d, "ref", "*.glb"))):
            name = os.path.basename(r)[:-4]
            tag = "ref_" + name
            dist = jload(os.path.join(d, "dist_%s.json" % tag))
            g = jload(os.path.join(d, "kgate_%s" % tag, "gate.json")) or {"ok": None, "fails": ["no gate.json"]}
            x = dist["distance"] if dist else None
            s = sc.get(tag) or {}
            rows.append({"prop": p, "arm": "ref_VC (game)", "lod": int(name[-1]), "budget": BUD[p][int(name[-1])],
                         "tris": dist["candidate_faces"] if dist else None, "quad_share": None, "nonmanifold": None, "boundary": None,
                         "kgate_ok": g.get("ok"), "kgate_fails": g.get("fails"),
                         "haus_mm": round(1000 * x["hausdorff"], 2) if x else None,
                         "mean_r2c_mm": round(1000 * x["ref_to_cand"]["mean"], 3) if x else None,
                         "mean_c2r_mm": round(1000 * x["cand_to_ref"]["mean"], 3) if x else None,
                         "iou_mean": s.get("s1_iou_mean"), "iou_min": s.get("s1_iou_min"), "loops": [], "loops_all": None, "released": [], "symgate": None,
                         "extra": [], "flow_mean": None, "flow_p95": None, "mirror": None, "mirror_dist": None,
                         "field_mean": None, "guided": False, "sym": False})
    f = lambda v, n=2: "-" if v is None else ("%.*f" % (n, v))
    out = ["| prop | LOD | arm | tris / budget | quads | nm / bnd | game gate | Hausdorff mm | mean mm (H->L / L->H) | S1 IoU mean / min | exact loops exist (released) | extra loops | symmetry gate | cross-field mean deg | quad-edge mean / p95 deg | mirror identical | M4 gate line |",
           "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in sorted(rows, key=lambda r: (r["prop"], r["lod"], r["arm"])):
        kg = "-" if r["kgate_ok"] is None and r["kgate_fails"] == ["no gate.json"] else ("ok" if r["kgate_ok"] else "FAIL " + ",".join(r["kgate_fails"] or []))
        lp = "-" if not r["loops"] else "%d/%d %s" % (sum(1 for _, e in r["loops"] if e), len(r["loops"]), ",".join(i for i, e in r["loops"] if not e) and "(missing: " + ",".join(i for i, e in r["loops"] if not e) + ")")
        if r["released"]:
            lp += " (released: " + ",".join(r["released"]) + ")"
        sg = r["symgate"]
        sgs = "-" if not sg else ("%s (%.3f diag)" % ("applied" if sg["applied"] else "SKIPPED", sg["hausdorff_rel"]))
        ex = "-" if not r["extra"] else "%d/%d" % (sum(1 for _, e in r["extra"] if e), len(r["extra"]))
        if r["guided"]:
            why = []
            if not r["loops_all"]:
                why.append("loops")
            if r["field_mean"] is None or r["field_mean"] >= 5:
                why.append("field")
            if r["flow_mean"] is None or r["flow_mean"] >= 10:
                why.append("edge")
            if r["sym"] and not r["mirror"]:
                why.append("mirror")
            r["gate"] = "PASS" if not why else "FAIL (" + ",".join(why) + ")"
        else:
            r["gate"] = "-"
        out.append("| %s | %d | %s | %s / %d | %s | %s | %s | %s | %s / %s | %s / %s | %s | %s | %s | %s | %s / %s | %s | %s |" % (
            r["prop"], r["lod"], r["arm"], r["tris"], r["budget"], f(r["quad_share"], 3),
            "-" if r["nonmanifold"] is None else "%d / %d" % (r["nonmanifold"], r["boundary"]), kg, f(r["haus_mm"]),
            f(r["mean_r2c_mm"], 3), f(r["mean_c2r_mm"], 3), f(r["iou_mean"], 4), f(r["iou_min"], 4), lp, ex, sgs,
            f(r["field_mean"]), f(r["flow_mean"]), f(r["flow_p95"], 1), "-" if r["mirror"] is None or not r["sym"] else ("yes (%.1e)" % r["mirror_dist"] if r["mirror"] else "NO"), r["gate"]))
    # item 1 target (rework-2): guided barrel arms at LOD2 vs the no-guide arm
    none2 = next((r for r in rows if r["prop"] == "barrel" and r["arm"] == "none" and r["lod"] == 2), None)
    out.append("")
    for r in rows:
        if r["prop"] == "barrel" and r["lod"] == 2 and r["guided"] and none2:
            hok = r["haus_mm"] is not None and none2["haus_mm"] is not None and r["haus_mm"] <= none2["haus_mm"]
            iok = None if r["iou_mean"] is None or none2["iou_mean"] is None else r["iou_mean"] >= none2["iou_mean"] - 0.01
            out.append("item-1 target, barrel %s L2: Hausdorff %s <= %s mm %s; S1 IoU %s >= %s - 0.01 %s" % (r["arm"], f(r["haus_mm"]), f(none2["haus_mm"]), "PASS" if hok else "FAIL",
                       f(r["iou_mean"], 4), f(none2["iou_mean"], 4), "-" if iok is None else ("PASS" if iok else "FAIL")))
    open(os.path.join(run, "gate_table_v03.md"), "w").write("\n".join(out) + "\n")
    json.dump({"rows": rows}, open(os.path.join(run, "gate_table_v03.json"), "w"), indent=1)
    print("\n".join(out))


if __name__ == "__main__":
    main()
