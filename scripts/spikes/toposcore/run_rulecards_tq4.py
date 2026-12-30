"""FYM-TQ4 proof: score every candidate of the 34 held-out cases with the rule-card checklist and report
agreement with the pre-registered priors. Usage: run_rulecards_tq4.py results_v12.json out.json
Selection rules are the two named in rulecards_tq4_weights.json (fixed before this was run)."""
from __future__ import annotations
import json, sys
from toposcore.mesh_io import load_poly_mesh
from toposcore.rulecards_tq4 import check


def main(res_path, out_path):
    res = json.load(open(res_path))
    pm = json.load(open(res_path.replace("results_v12.json", "pm.json"))) if False else None
    rows = []
    for c in res["oos_cases"]:
        if c["in_sample"]:
            continue
        arms = {a["arm"]: a for a in c["arms"]}
        valid = [n for n, a in arms.items() if (a.get("bench_score") or {}).get("manifold")]
        band = c["picks_strict"]["tq1_abs"]["band_arms"]
        sc = {}
        for n in valid:
            sc[n] = check(load_poly_mesh(arms[n]["path"]))
        def best(pool):
            if not pool:
                return None
            return sorted(pool, key=lambda n: (-sc[n]["score"], arms[n]["bench_score"]["mean_vis"]))[0]
        rows.append(dict(key=c["key"], prior=c["prior_arm"], valid=valid, band=band,
                         scores={n: sc[n]["score"] for n in valid},
                         detail={n: sc[n]["measured"] for n in valid},
                         pick_band=best([n for n in band if n in sc]), pick_all=best(valid),
                         v12=dict(tq1_abs=c["picks_strict"]["tq1_abs"]["pick"],
                                  one_sided=c["picks_strict"]["one_sided_usable_floor"]["pick"],
                                  topo_only=c["picks_strict"]["topo_only"]["pick"])))
        print(rows[-1]["key"], rows[-1]["prior"], rows[-1]["pick_band"], rows[-1]["pick_all"], flush=True)
    json.dump(rows, open(out_path, "w"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
