"""M3 band table (tools/m3_band_v01.sh output): per working copy of the M2 sweep band and of the face-count ladder,
the quad extraction's numbers at the barrel's budgets; then a summary (min / median / max) per group.
python3 -I m3_band_table_v01.py <band dir>  -> <band dir>/band_table_v01.md"""
import glob
import json
import os
import statistics
import sys


def main():
    d = sys.argv[1]
    rows = []
    for rj in sorted(glob.glob(os.path.join(d, "*", "quad_report.json"))):
        tag = os.path.basename(os.path.dirname(rj))
        r = json.load(open(rj))["report"]
        x = r["extraction"]["extract"]
        o = r["extraction"]["offsets"]
        l0 = r["lods"][0]
        try:
            dist = json.load(open(os.path.join(os.path.dirname(rj), "dist_L0.json")))["distance"]
        except (OSError, ValueError, KeyError):
            dist = None
        rows.append({"tag": tag, "group": "face-count" if tag.startswith("fc") else "sw8", "work_faces": r["work_faces"],
                     "field_sing": r["field"]["singularities"], "singular_faces": o["singular_faces"],
                     "raw_quad_share": round(x["quads"] / max(1, x["quads"] + x["tris"]), 3), "refused": x["refused"],
                     "lod0_tris": l0["tris"], "lod0_quad_share": round(l0["quad_share"], 3),
                     "lod_defects": sum(sum(l["defects_in_reduce_refit"][2:]) for l in r["lods"]),
                     "lod0_irregular": round(l0["irregular_share"], 3),
                     "fallback_lods": sum(1 for l in r["lods"] if l["reduce"]["tri_fallback"]),
                     "inverted_lod0": l0["flipped_vs_high"],
                     "haus_mm": round(1000 * dist["hausdorff"], 1) if dist else None,
                     "mean_mm": round(1000 * dist["ref_to_cand"]["mean"], 2) if dist else None})
    keys = ["work_faces", "field_sing", "singular_faces", "raw_quad_share", "refused", "lod0_tris", "lod0_quad_share",
            "lod0_irregular", "lod_defects", "fallback_lods", "inverted_lod0", "haus_mm", "mean_mm"]
    out = ["| copy | " + " | ".join(keys) + " |", "|---" * (len(keys) + 1) + "|"]
    for r in rows:
        out.append("| %s | " % r["tag"] + " | ".join(str(r[k]) for k in keys) + " |")
    out += ["", "| group (n) | " + " | ".join(keys) + " |", "|---" * (len(keys) + 1) + "|"]
    for g in ("sw8", "face-count"):
        rs = [r for r in rows if r["group"] == g]
        if not rs:
            continue
        cells = []
        for k in keys:
            v = [r[k] for r in rs if r[k] is not None]
            cells.append("%s / %s / %s" % (min(v), round(statistics.median(v), 3), max(v)) if v else "-")
        out.append("| %s (%d) min / median / max | " % (g, len(rs)) + " | ".join(cells) + " |")
    open(os.path.join(d, "band_table_v01.md"), "w").write("\n".join(out) + "\n")
    json.dump(rows, open(os.path.join(d, "band_table_v01.json"), "w"), indent=1)
    print("\n".join(out[-4:]))


if __name__ == "__main__":
    main()
