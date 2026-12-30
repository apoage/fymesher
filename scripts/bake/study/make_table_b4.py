"""FYM-B4 table from run_b4.py results: lit / unlit PSNR of A2, B1 (old bake) and B1n (bake with metal / rough /
emission), texture bytes in the GLB, bake seconds, peak RSS; W / T / L via make_table.wtl (same tie band).

    python3 scripts/bake/study/make_table_b4.py RESULTS_DIR > table.md
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import make_table  # noqa: E402

PCTS = ("25", "10", "4")


def fmt(c, mode="lit"):
    if not c or "error" in c or mode not in c:
        return "n/a"
    return f"{c[mode]['psnr']:.2f}"


def table(results: list[dict]) -> str:
    L = ["| model | % | A2 lit | B1 old lit | B1 new lit | new - old | new - A2 | B1 old / new unlit | SSIM lit old / new "
         "| tex KB old / new | bake s old / new | peak RSS MB old / new | metalrough / emission in the GLB |",
         "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|"]
    for r in results:
        for p in PCTS:
            c = r["cells"].get(p, {})
            a2, b1, bn = c.get("A2"), c.get("B1"), c.get("B1n")
            if not bn or "error" in bn:
                L.append(f"| {r['model']} | {p} | {fmt(a2)} | {fmt(b1)} | n/a | | | | | | | | |")
                continue
            mp = bn["maps"]
            mr = mp["metalrough"]
            em = mp["emission"]
            mrs = "texture" if mr["file"] else f"factors {mr['factor']}"
            ems = "texture" if em["file"] else ("factor " + str(em["factor"]) if em["factor"] else "none")
            L.append(
                f"| {r['model']} | {p} | {fmt(a2)} | {fmt(b1)} | {fmt(bn)} | "
                f"{bn['lit']['psnr'] - b1['lit']['psnr']:+.2f} | {bn['lit']['psnr'] - a2['lit']['psnr']:+.2f} | "
                f"{fmt(b1, 'unlit')} / {fmt(bn, 'unlit')} | {b1['lit']['ssim']:.4f} / {bn['lit']['ssim']:.4f} | "
                f"{b1['tex_bytes_glb'] / 1024:.0f} / {bn['tex_bytes_glb'] / 1024:.0f} | "
                f"{b1['bake_seconds']} / {bn['bake_seconds']} | {b1['peak_rss_mb']} / {bn['peak_rss_mb']} | "
                f"{mrs}; emission {ems} |")
    L += ["", f"W / T / L (lit PSNR, tie band {make_table.TIE_DB} dB, first arm's view):", "",
          "| pair | 25 % | 10 % | 4 % |", "|---|---|---|---|"]
    for a, b in (("B1n", "A2"), ("B1", "A2"), ("B1n", "B1")):
        L.append(f"| {a} vs {b} | " + " | ".join("{}W / {}T / {}L".format(*make_table.wtl(results, a, b, p))
                                                for p in PCTS) + " |")
    L += ["", "| pair (unlit) | 25 % | 10 % | 4 % |", "|---|---|---|---|"]
    for a, b in (("B1n", "A2"), ("B1n", "B1")):
        L.append(f"| {a} vs {b} | " + " | ".join("{}W / {}T / {}L".format(*make_table.wtl(results, a, b, p, "unlit"))
                                                for p in PCTS) + " |")
    unb = {r["model"]: next((c["B1n"].get("unbaked_features") for c in r["cells"].values()
                             if "B1n" in c and "error" not in c["B1n"]), None) for r in results}
    L += ["", "unbaked_features reported by bake.py (high model):", ""]
    L += [f"- {m}: {json.dumps(u) if u else 'none'}" for m, u in unb.items()]
    return "\n".join(L) + "\n"


def main(argv=None) -> int:
    d = Path((argv or sys.argv[1:])[0])
    results = [json.loads(p.read_text()) for p in sorted(d.glob("*.json"))]
    sys.stdout.write(table(results))
    return 0


if __name__ == "__main__":
    sys.exit(main())
