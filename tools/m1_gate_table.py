"""M1 gate table from one chain's outputs (out/m1_v02 layout): fymesher clean JSON + the project's T210 gate JSON +
idempotence + remesh. Prints markdown. python3 -I m1_gate_table.py <chain dir>"""
import json, os, sys

D = sys.argv[1]
J = lambda *p: json.load(open(os.path.join(D, *p)))  # noqa: E731
rows = []
for p, need_closed in (("shotgun", False), ("barrel", True), ("cooler", False)):
    try:
        s = J(p, "summary.json"); r = J(p, "clean_v01.json")
        g = J("gate_" + p, "gate_v01.json"); i = J(p, "idem_summary.json"); m = J(p, "remesh3200_voting_v01.json")
    except (FileNotFoundError, json.JSONDecodeError) as e:
        rows.append("| %s | not ready: %s |" % (p, getattr(e, "filename", None) or e)); continue
    t = s["topology"]
    tri_ok = t["nonmanifold_edges"] == 0 and t["inconsistent_edges"] == 0 and t["degenerate_faces"] == 0
    share = s["open_share_of_drop"]
    closed_ok = (t["closed_manifold"] and t["boundary_edges"] == 0 and g["components_after"] == 1) if need_closed else None
    idem = i["dropped_per_pass"][0] / max(1, i["tris_in"])
    bh_lim = g["back_hit_max_before"] + 0.0002
    checks = {
        "nm/inc/deg 0": tri_ok,
        "open<=1%": share <= 0.01,
        "barrel closed+1comp": closed_ok,
        "skin<=1%": g["skin_band_share_after"] <= 0.01,
        "odd<=1%": g["share_odd_after"] <= 0.01,
        "neg<=0.1%": g["tris_neg_share_after"] <= 0.001,
        "backhit<=before+0.02pt": g["back_hit_max_after"] <= bh_lim + 1e-12,
        "idem<=0.1%": idem <= 0.001,
        "remesh runs": m["topology"]["nonmanifold_edges"] == 0,
    }
    if p == "cooler":
        rss = s["peak_rss_mb"]; sec = s["seconds"]
        checks["cost<=10min,12GB"] = sec <= 600 and rss <= 12 * 1024
    rows.append("| %s | %d -> %d | %s / %s (%.3f %%) | %s | %s / %s | %.3f %% | %.3f %% | %.4f %% | %.3f %% -> %.3f %% | %d / %d (%.4f %%) | %d (%d run%s) | %.0f s / %.0f MB | %s |" % (
        p, s["tris_in"], s["tris_out"], s["boundary_edges_final"], s["boundary_edges_after_drop"], 100 * share,
        "%d/%d/%d" % (t["nonmanifold_edges"], t["inconsistent_edges"], t["degenerate_faces"]),
        t["closed_manifold"], g["components_after"], 100 * g["skin_band_share_after"], 100 * g["share_odd_after"],
        100 * g["tris_neg_share_after"], 100 * g["back_hit_max_before"], 100 * g["back_hit_max_after"],
        i["dropped_per_pass"][0], i["tris_in"], 100 * idem, m["topology"]["faces"], len(m["budget_runs"]),
        "s" if len(m["budget_runs"]) > 1 else "", s["seconds"], s["peak_rss_mb"],
        " ".join(("PASS" if v else "FAIL") + ":" + k for k, v in checks.items() if v is not None)))
print("| prop | tris in -> out | open edges final / after drop (share) | nm/inc/deg | closed / comps (game) | skin band | share_odd | neg-vol tris | back-hit worst before -> after | idempotence dropped | remesh 3200 faces | clean cost | checks |")
print("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
print("\n".join(rows))
