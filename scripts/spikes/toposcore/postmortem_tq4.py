"""FYM-TQ4 step 1: post-mortem of the v1.2 held-out selection on the 34 OOS cases.

Reads the stored v1.2 result file (results_v12.json from lane FYM-TQ3v; path given on the command line),
touches no mesh, recomputes nothing. Writes a JSON and prints a markdown table.

Cause classes for a case where the headline v1.2 rule (tq1_abs, strict manifold) does not name the
pre-registered prior arm:
  NOT_GENERATED   the prior arm produced no candidate (generator failed / budget not reachable)
  NON_MANIFOLD    the prior arm exists but is non-manifold and the strict filter drops it
  OUT_OF_BAND     the prior arm is valid but outside the error band (the rule never sees it)
  SCORE_VS_PRIOR  the prior arm is in the band; the score ranks another arm above it
  DECIMATE_PICK   same, and the rule picked the tri-only decimate arm (decimate trap)
"""
from __future__ import annotations
import json, sys
from collections import Counter

RULE = "tq1_abs"


def analyse(res: dict) -> dict:
    rows = []
    for c in res["oos_cases"]:
        if c["in_sample"]:
            continue
        arms = {a["arm"]: a for a in c["arms"]}
        valid = [n for n, a in arms.items() if (a.get("bench_score") or {}).get("manifold")]
        pk = c["picks_strict"][RULE]
        band = pk["band_arms"]
        prior = c["prior_arm"]
        pick = pk["pick"]
        topo = {n: arms[n]["v12"]["topo_score"] for n in valid}
        if prior not in arms:
            cause = "NOT_GENERATED"
        elif prior not in valid:
            cause = "NON_MANIFOLD"
        elif prior not in band:
            cause = "OUT_OF_BAND"
        elif pick == prior:
            cause = "AGREE"
        else:
            cause = "DECIMATE_PICK" if pick == "decimate" else "SCORE_VS_PRIOR"
        # decidable: prior is a valid candidate and at least one other valid candidate exists
        decidable_any = prior in valid and len(valid) >= 2
        # reachable by a rule that works inside the error band
        decidable_band = prior in band and len(band) >= 2
        margin = None
        if prior in topo and pick in topo:
            margin = round(topo[pick] - topo[prior], 4)
        rows.append(dict(key=c["key"], prior=prior, pick=pick, cause=cause, valid=valid, band=band,
                         margin=margin, decidable_any=decidable_any, decidable_band=decidable_band,
                         topo={n: round(v, 3) for n, v in topo.items()},
                         err={n: (arms[n]["bench_score"] or {}).get("mean_vis") for n in valid}))
    n = len(rows)
    out = dict(n=n, rows=rows,
               causes=dict(Counter(r["cause"] for r in rows)),
               agree=sum(r["cause"] == "AGREE" for r in rows),
               decidable_any=sum(r["decidable_any"] for r in rows),
               decidable_band=sum(r["decidable_band"] for r in rows),
               prior_arm_hist=dict(Counter(r["prior"] for r in rows)))
    return out


if __name__ == "__main__":
    res = json.load(open(sys.argv[1]))
    o = analyse(res)
    json.dump(o, open(sys.argv[2], "w"), indent=1)
    print("| case | prior | pick | cause | margin | valid | in band |")
    print("|---|---|---|---|---:|---:|---:|")
    for r in o["rows"]:
        print(f"| {r['key']} | {r['prior']} | {r['pick']} | {r['cause']} | {r['margin']} | {len(r['valid'])} | {len(r['band'])} |")
    print({k: o[k] for k in ("n", "agree", "causes", "decidable_any", "decidable_band", "prior_arm_hist")})
