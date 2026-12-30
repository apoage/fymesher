#!/usr/bin/env python3
"""FYM-FS5 oracle-split parameter recovery: the function arms on each TRUE part crop (crop_parts.py), so the
parameter errors can be measured although the fused scene is declined (a diagnostic upper bound: today's code has no
fused-component split, so the split is handed over from the ground-truth labels).

    python oracle.py <variant dir> <results dir> --cli BIN --fs1 DIR --fs3 DIR --spike-python PY

Per crop (cube, bevel_cube, sphere, canister, soup): FS1 `run.py --probe --engine terms` (families box + bevel,
cylinder, cone, sphere, csg_program) and FS3 `bench_fs3.py real --family deformed` (rounded box / rounded cylinder
under taper, twist, bend). Writes <results>/oracle.json: every engine's best term per part, accepted?, loss, the
parameter errors against gt.json (score.param_errors) and, for the box parts, the z-rotation error (mod 90 deg).
"""
from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import scene_score as S  # noqa: E402

CROPS = ("cube", "bevel_cube", "sphere", "canister", "soup")


def sh(cmd, log, cwd=None, timeout=1200):
    full = ["timeout", "-s", "KILL", str(timeout), "prlimit", "--as=12000000000"] + [str(c) for c in cmd]
    with open(log, "w") as fh:
        return subprocess.run(full, stdout=fh, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, cwd=cwd).returncode


def zrot_deg(R) -> float:
    R = np.asarray(R, float)
    return math.degrees(math.atan2(R[1, 0], R[0, 0])) % 90.0


def rotvec_z_deg(r) -> float:
    r = np.asarray(r, float)
    th = float(np.linalg.norm(r))
    if th < 1e-12:
        return 0.0
    k = r / th
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    R = np.eye(3) + math.sin(th) * K + (1 - math.cos(th)) * K @ K
    return zrot_deg(R)


def ang90(a: float, b: float) -> float:
    d = abs((a - b) % 90.0)
    return min(d, 90.0 - d)


def norm_fs1(t: dict) -> tuple[str, dict]:
    p = t["params"]
    f = t["family"]
    if f == "box":
        return "box", {"half_extents": p["half"], "centre": p["c"], "bevel_r": p.get("bevel", 0.0),
                       "zrot_deg": zrot_deg(p["R"])}
    if f == "sphere":
        return "sphere", {"radius": p["r"], "centre": p["c"]}
    if f in ("cylinder", "cone"):
        c = np.asarray(p["c"], float) + np.asarray(p["axis"], float) * 0.5 * (p["h0"] + p["h1"])
        return "cylinder", {"radius": 0.5 * (p["r0"] + p["r1"]), "height": p["h1"] - p["h0"], "centre": c.tolist()}
    return f, {}


def norm_fs3(p: dict) -> tuple[str, dict]:
    a, b, h = p["half"]
    if p["kind"] == "rbox":
        return "box", {"half_extents": [a, b, h], "centre": p["c"], "bevel_r": p["r"], "zrot_deg": rotvec_z_deg(p["rot"]),
                       "taper": p["taper"], "twist": p["twist"], "bend_deg": math.degrees(p["bend"])}
    return "cylinder", {"radius": 0.5 * (a + b), "height": 2 * h, "centre": p["c"], "bend_deg": math.degrees(p["bend"]),
                        "taper": p["taper"]}


GT_FAMILY = {"cube": "box", "bevel_cube": "box", "sphere": "sphere", "canister": "cylinder", "soup": None}


def errors(part: str, fam: str, found: dict, gt: dict) -> dict:
    want = GT_FAMILY[part]
    if want is None or fam != want or not found:
        return {"family_match": False}
    e = S.param_errors({"box": "box_with_bevel" if part == "bevel_cube" else "box"}.get(fam, fam), found, gt)
    e["family_match"] = True
    if fam == "box" and "zrot_deg" in found:
        e["zrot_err_deg"] = round(ang90(found["zrot_deg"], gt.get("rotation_deg_z", 0.0)), 3)
    if part == "canister" and "bend_deg" in found:
        e["bend_err_deg"] = round(abs(found["bend_deg"] - gt["bend_deg"]), 3)
    return e


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("vdir", type=Path)
    ap.add_argument("res", type=Path)
    ap.add_argument("--cli", required=True)
    ap.add_argument("--fs1", type=Path, required=True)
    ap.add_argument("--fs3", type=Path, required=True)
    ap.add_argument("--spike-python", required=True)
    a = ap.parse_args(argv)
    gt = json.loads((a.vdir / "gt.json").read_text())["parts"]
    od = a.res / "oracle"
    od.mkdir(parents=True, exist_ok=True)
    out = {}
    for part in CROPS:  # bounded: 5 crops x 2 engines
        crop = a.res / "oracle_crops" / f"{part}.obj"
        row: dict = {}
        d1 = od / f"fs1_{part}"
        if not (d1 / "program.json").is_file():
            row["fs1_rc"] = sh([a.spike_python, a.fs1 / "scripts" / "structure" / "run.py", "--in", crop, "--out", d1,
                                "--probe", "--engine", "terms", "--fymesher", a.cli], od / f"fs1_{part}.log")
        if (d1 / "program.json").is_file():
            p = json.loads((d1 / "program.json").read_text())
            terms = sorted(p.get("terms") or [], key=lambda t: t["loss_h"])
            row["fs1"] = {"found": p["decision"]["found"], "n_terms": len(terms)}
            if terms:
                t = terms[0]
                fam, nf = norm_fs1(t)
                row["fs1"].update({"family": t["family"], "math": t["math"], "loss_h": round(t["loss_h"], 3),
                                   "accepted": t["region_accepted"], "params": nf,
                                   "errors": errors(part, fam, nf, gt[part])})
        d3 = od / f"fs3_{part}"
        rj = d3 / "deformed" / "real" / f"{part}.json"
        if not rj.is_file():
            row["fs3_rc"] = sh([a.spike_python, a.fs3 / "scripts" / "structure" / "terms" / "bench_fs3.py", "real", crop,
                                d3, "--family", "deformed", "--name", part], od / f"fs3_{part}.log",
                               cwd=a.fs3 / "scripts" / "structure" / "terms")
        if rj.is_file():
            r = json.loads(rj.read_text())
            ps = [q for q in r.get("parts", []) if "params" in q]
            if ps:
                q = max(ps, key=lambda q: q["area_share"])
                fam, nf = norm_fs3(q["params"])
                row["fs3_deformed"] = {"accepted": q["accepted"], "math": q["describe"],
                                       "loss": round(q["loss"]["loss"], 4), "params": nf,
                                       "errors": errors(part, fam, nf, gt[part])}
            else:
                row["fs3_deformed"] = {"accepted": False, "note": "no searched component"}
        out[part] = row
        print(part, json.dumps(row, default=str)[:300], flush=True)
    (a.res / "oracle.json").write_text(json.dumps(out, indent=1, sort_keys=True, default=float) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
