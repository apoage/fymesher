#!/usr/bin/env python3
"""Opt-in UV unwrap of a low-poly GLB (FYM-X1b): writes a clean UV layer, nothing else (no texture baking).

    python3 scripts/uv/unwrap.py --in low.glb --out low_uv.glb [--method uvunwrap] [--set 0|1]

--set 0 (default) writes TEXCOORD_0 (replaces an existing UV0); --set 1 writes TEXCOORD_1 and leaves an existing
TEXCOORD_0 untouched (the project keeps several UV layers: readable UV0, packed UV1).
Every result is checked (uv_metrics: 0 flipped and 0 overlapping UV triangles). If the chosen method fails the check,
the baseline (Blender Smart UV 66 deg, as scripts/bake does it) is tried with a warning; if that fails too, nothing
is written and the exit code is 3. A JSON report goes to stdout. Exit 2 = bad input / missing package.
Methods: see methods.METHODS; the default is the X1b winner (scripts/uv/README.md has the measured table).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import methods  # noqa: E402
from glb_io import GlbError, read_glb  # noqa: E402
from uv_metrics import qualified, uv_metrics  # noqa: E402

DEFAULT_METHOD = "uvunwrap"  # X1b winner (out/unwrap_v01/table.md)
REPORT_KEYS = ("islands", "single_tri_islands", "seam_ratio", "stretch_l2", "angle_dist_mean", "packing",
               "td_spread", "flipped", "overlap_faces", "straight_share")


def _try(V, F, method):
    uv, sec = methods.unwrap(V, F, method)
    m = uv_metrics(V, F, uv)
    return uv, sec, m


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--in", dest="inp", required=True, help="input .glb (triangle meshes)")
    ap.add_argument("--out", required=True, help="output .glb")
    ap.add_argument("--method", default=DEFAULT_METHOD, choices=methods.METHODS)
    ap.add_argument("--set", dest="uvset", type=int, default=0, choices=(0, 1), help="UV set to write (default 0)")
    a = ap.parse_args(argv)
    try:
        glb = read_glb(a.inp)
    except (OSError, GlbError) as e:
        print(f"unwrap.py: error: {e}", file=sys.stderr)
        return 2
    V, F, _ = glb.welded()
    used, fell_back, warnings = a.method, False, []
    try:
        uv, sec, m = _try(V, F, a.method)
    except methods.MissingPackage as e:
        print(f"unwrap.py: error: {e}", file=sys.stderr)
        return 2
    except Exception as e:  # noqa: BLE001  the method itself broke: treat like a failed check
        uv, sec, m = None, 0.0, {"valid": False, "error": f"{type(e).__name__}: {e}"[:300]}
    if uv is None or not qualified(m):
        why = m.get("error") or f"flipped {m.get('flipped')}, overlapping {m.get('overlap_faces')}"
        warnings.append(f"method {a.method} failed the UV check ({why}); falling back to {methods.BASELINE}")
        print(f"unwrap.py: warning: {warnings[-1]}", file=sys.stderr)
        if a.method == methods.BASELINE:
            print("unwrap.py: error: the baseline itself failed the UV check; nothing written", file=sys.stderr)
            return 3
        used, fell_back = methods.BASELINE, True
        try:
            uv, sec, m = _try(V, F, methods.BASELINE)
        except Exception as e:  # noqa: BLE001
            print(f"unwrap.py: error: baseline {methods.BASELINE} failed: {e}", file=sys.stderr)
            return 3
        if not qualified(m):
            print(f"unwrap.py: error: baseline {methods.BASELINE} also failed the UV check (flipped "
                  f"{m.get('flipped')}, overlapping {m.get('overlap_faces')}); nothing written", file=sys.stderr)
            return 3
    glb.write_uv(a.out, uv, a.uvset)
    print(json.dumps({"in": a.inp, "out": a.out, "set": a.uvset, "method": used, "requested": a.method,
                      "fell_back": fell_back, "warnings": warnings, "seconds": round(sec, 4),
                      "faces": int(len(F)), **{k: m.get(k) for k in REPORT_KEYS}}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
