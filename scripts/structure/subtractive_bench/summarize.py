"""FYM-FS7: the 20-shape x 3-variant table from eval_search.py rows (search_<v>.jsonl) and run_ladder.py rows
(ladder_<v>.jsonl): recovered (family + count + every parameter within 3 %), the ladder checks and the holes kept.

    python summarize.py OUT_DIR  ->  OUT_DIR/table.md
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

VARIANTS = ("clean", "noise", "voxel")


def rows(p: Path) -> dict[str, dict]:
    if not p.is_file():
        return {}
    return {r["shape"]: r for r in (json.loads(x) for x in p.read_text().splitlines() if x.strip())}


def main() -> int:
    d = Path(sys.argv[1])
    S = {v: rows(d / f"search_{v}.jsonl") for v in VARIANTS}
    L = {v: rows(d / f"ladder_{v}.jsonl") for v in VARIANTS}
    SV = {v: rows(d / f"searchvis_{v}.jsonl") for v in VARIANTS}
    names = sorted(set().union(*[set(x) for x in S.values()]))
    out = ["| shape | cuts GT | " + " | ".join(f"{v}: rec / rec(vis) / ladder tris, err, closed / genus min,300,3000"
                                              for v in VARIANTS) + " |",
           "|---" * (2 + len(VARIANTS)) + "|"]
    tot = {v: [0, 0, 0, 0, 0, 0] for v in VARIANTS}   # recovered, ladder ok, tris mono, err mono, watertight, rec(vis)
    for n in names:
        cells = []
        gt = None
        for v in VARIANTS:
            s, lad = S[v].get(n), L[v].get(n)
            if s is None:
                cells.append("-")
                continue
            gt = s["n_gt"]
            rec = f"{'Y' if s['recovered'] else 'N'} {s['params_ok']}/{s['n_gt']}"
            tot[v][0] += int(s["recovered"])
            sv = SV[v].get(n)
            if sv is not None:
                rec += f" / {'Y' if sv['recovered'] else 'N'} {sv['params_ok']}/{sv['n_gt']}"
                tot[v][5] += int(sv["recovered"])
            if lad is None:
                cells.append(rec + " / -")
                continue
            tot[v][1] += int(bool(lad.get("all_ok")))
            tot[v][2] += int(bool(lad.get("tris_monotone")))
            tot[v][3] += int(bool(lad.get("error_monotone")))
            tot[v][4] += int(bool(lad.get("watertight_all")))
            g = ",".join(str(x.get("genus")) for x in lad.get("levels", []))
            t = ",".join(str(x.get("tris")) for x in lad.get("levels", []))
            cells.append(f"{rec} / {'Y' if lad.get('tris_monotone') else 'N'} ({t}), "
                         f"{'Y' if lad.get('error_monotone') else 'N'}, {'Y' if lad.get('watertight_all') else 'N'}"
                         f" / {g}")
        out.append(f"| {n} | {gt} | " + " | ".join(cells) + " |")
    out.append("")
    for v in VARIANTS:
        r, ok, tm, em, wt, rv = tot[v]
        out.append(f"- {v}: recovered {r}/{len(S[v])} (with visibility weights {rv}/{len(SV[v])}); ladder ok {ok}/{len(L[v])}, triangles monotone {tm}, "
                   f"error monotone {em}, watertight at every level {wt}")
    (d / "table.md").write_text("\n".join(out) + "\n")
    print("\n".join(out[-3:]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
