"""FYM-FS13 mutants: each mutant edits one line of the code, runs the FS13 tests, restores the file.

    python3 mutants.py [--cli-tests]     (from the repository root; FYMESHER_BIN for the CLI tests)

A mutant is KILLED when the test run fails (rc != 0). The original file is always restored (try / finally), and
`git diff --quiet` on the mutated file is checked afterwards."""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
S = "scripts/structure/"
TEST = S + "tests/test_fs13_regions_partial.py"
UNIT = "not run_partial and not byte_identical and not decline_exit"
MUTANTS = [
    ("M1 rest-edge (non-manifold) check off", S + "region_partial.py",
     "        if inner & eR:", "        if False and inner & eR:", UNIT),
    ("M2 surface-deviation check off", S + "region_partial.py",
     "    if float(np.abs(d).max()) > lim:", "    if False:", UNIT),
    ("M3 systematic-error line ignored", S + "region_partial.py",
     "        acc = loss <= accept_h and res[\"p90_h\"] <= cover_h and res[\"bias_h\"] <= BIAS_H",
     "        acc = loss <= accept_h and res[\"p90_h\"] <= cover_h", UNIT),
    ("M4 hole fill ignores the surface test", S + "region_partial.py",
     "                    if on_surface is None or bool(on_surface(k, idx).all()):",
     "                    if True:", UNIT),
    ("M5 strip triangle wound the wrong way", S + "region_partial.py",
     "            tris.append((\"a\", i % m, \"b\", order_b[(j + 1) % n], \"b\", order_b[j % n]))",
     "            tris.append((\"a\", i % m, \"b\", order_b[j % n], \"b\", order_b[(j + 1) % n]))", UNIT),
    ("M6 boundary-identity check off", S + "region_partial.py",
     "    if bS != bT:", "    if False:", UNIT),
    ("M7 run.py always partial (default not identical)", S + "run.py",
     "    partial = getattr(a, \"regions\", \"whole\") == \"partial\"", "    partial = True", "byte_identical"),
    ("M8 the cook ignores the redraw", S + "terms_engine.py",
     "            Vp, Fp, rows = RP.apply_to_mesh(Vc, Fc, props, in_C, in_lab, an[\"h\"], Level_res, res_closed)",
     "            Vp, Fp, rows = Vc, Fc, []", "run_partial"),
]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cli-tests", action="store_true", help="also run the mutants whose killing test needs the CLI")
    ap.add_argument("--python", default=sys.executable)
    a = ap.parse_args(argv)
    rows = []
    for name, rel, old, new, sel in MUTANTS:
        if sel != UNIT and not a.cli_tests:
            rows.append((name, "not run (needs --cli-tests)"))
            continue
        p = ROOT / rel
        src = p.read_text()
        if src.count(old) != 1:
            rows.append((name, f"ERROR: pattern found {src.count(old)} times"))
            continue
        try:
            p.write_text(src.replace(old, new))
            r = subprocess.run(["timeout", "-s", "KILL", "900", "setsid", "-w", a.python, "-m", "pytest", "-q",
                                "-p", "no:cacheprovider", TEST, "-k", sel], cwd=ROOT, capture_output=True, text=True,
                               stdin=subprocess.DEVNULL, env=os.environ.copy())
            last = (r.stdout.strip().splitlines() or [""])[-1]
            rows.append((name, ("KILLED" if r.returncode != 0 else "SURVIVED") + f" (rc {r.returncode}: {last})"))
        finally:
            p.write_text(src)
        if subprocess.run(["git", "diff", "--quiet", "--", rel], cwd=ROOT).returncode != 0:
            rows.append((name, "ERROR: file not restored"))
        print(rows[-1], flush=True)
    for n, v in rows:
        print(f"| {n} | {v} |")
    return 0


if __name__ == "__main__":
    sys.exit(main())
