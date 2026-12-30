#!/usr/bin/env python3
"""FYM-BK5: before / after measurements of the baker gap fixes against main's CLI (public models only).

    identity: per model, three pairs of default-flag bakes (main CLI vs this branch's CLI):
      A  default flags (1024 px, normal,height,color): the default gutter is now 16 px -> only texels outside the UV
         interior may differ (mask diff: interior = the low's UV raster eroded by 1 px, as parity_bk3.py);
      B  the same + `--margin-px 8` on the new CLI: every PNG and low_baked.glb byte-identical (`cmp`);
      C  all 11 map types at 512 px (default gutter stays 8): every file byte-identical.
    rss: peak RSS (`/usr/bin/time -v`) and report `high_heap_bytes` of `--maps normal` on si-shuttle-discovery.

Every fymesher run: `timeout -s KILL 900 prlimit --as=12000000000`, one at a time. Results: JSON + CSV under --work.

    python3 scripts/bake/bk5_measure.py identity --old <main cli> --new <branch cli> --work $TMPDIR/ident
    python3 scripts/bake/bk5_measure.py rss --old <main cli> --new <branch cli> --work $TMPDIR/rss
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "study"))
import parity_bk3 as pb  # noqa: E402

RAW = Path.home() / ".cache" / "fymesher-bench" / "raw"
MODELS = [
    ("khr-traffic-cone", "khr-traffic-cone/TrafficCone.glb", 0.10),
    ("khr-toy-car", "khr-toy-car/ToyCar.glb", 0.10),
    ("si-shuttle-discovery", "si-shuttle-discovery/Orbiter_Space_Shuttle_OV-103_Discovery-150k-4096.glb", 0.06),
    ("rocker-arm", "rocker-arm/rocker-arm.obj", 0.10),
]
ALL_MAPS = "normal,height,color,position,id,ao,bent_normal,thickness,curvature,metalrough,emission"
CAP = ["timeout", "-s", "KILL", "900", "prlimit", "--as=12000000000"]


def run(argv: list[str], label: str) -> subprocess.CompletedProcess:
    cp = subprocess.run(argv, capture_output=True, text=True)
    if cp.returncode != 0:
        raise SystemExit(f"{label}: exit {cp.returncode}\n{cp.stderr[-2000:]}")
    return cp


def face_count(cli: str, mesh: Path) -> int:
    cp = run(CAP + [cli, "info", str(mesh)], f"info {mesh.name}")
    return int(json.loads(cp.stdout)["topology"]["faces"])


def bake(cli: str, high: Path, low: Path, out: Path, extra: list[str]) -> None:
    if out.exists():
        for f in out.iterdir():
            f.unlink()
    run(CAP + [cli, "bake", "--high", str(high), "--low", str(low), "-o", str(out), "--allow-open"] + extra,
        f"bake {out.name}")


def files_of(d: Path) -> list[str]:
    return sorted(f.name for f in d.iterdir() if f.suffix in (".png", ".glb"))


def img(p: Path) -> np.ndarray:
    a = np.asarray(Image.open(p))
    return a if a.ndim == 3 else a[:, :, None]


def identity(a: argparse.Namespace) -> None:
    work = Path(a.work)
    work.mkdir(parents=True, exist_ok=True)
    rows = []
    for mid, rel, frac in MODELS:
        high = RAW / rel
        mdir = work / mid
        mdir.mkdir(exist_ok=True)
        target = max(500, int(face_count(a.old, high) * frac))
        low = pb.prepare_low_mesh(Path(a.old), high, target, mdir, env=None)
        for case, old_extra, new_extra in [
            ("A_default_1024", [], []),
            ("B_margin8_1024", [], ["--margin-px", "8"]),
            ("C_allmaps_512", ["--maps", ALL_MAPS, "--size", "512", "--rays", "16"],
             ["--maps", ALL_MAPS, "--size", "512", "--rays", "16"]),
        ]:
            o_old, o_new = mdir / f"{case}_old", mdir / f"{case}_new"
            bake(a.old, high, low, o_old, old_extra)
            bake(a.new, high, low, o_new, new_extra)
            names = files_of(o_old)
            assert names == files_of(o_new), (mid, case, names, files_of(o_new))
            same = [n for n in names if (o_old / n).read_bytes() == (o_new / n).read_bytes()]
            row = {"model": mid, "case": case, "files": len(names), "identical_files": len(same),
                   "differing": [n for n in names if n not in same]}
            if case.startswith("A"):
                size = 1024
                interior = pb.glb_uv_interior_mask(low, size)
                diff_tex = diff_in = 0
                for n in names:
                    if n.endswith(".png") and n not in same:
                        x, y = img(o_old / n), img(o_new / n)
                        d = np.any(x != y, axis=2)
                        diff_tex += int(d.sum())
                        diff_in += int((d & interior).sum())
                row.update({"differing_texels": diff_tex, "differing_texels_in_uv_interior": diff_in,
                            "uv_interior_texels": int(interior.sum())})
                rep_o = json.loads((o_old / "bake_report.json").read_text())
                rep_n = json.loads((o_new / "bake_report.json").read_text())
                row["margin_old_new"] = [rep_o["margin_px"], rep_n["margin_px"]]
                row["hit_texels_equal"] = all(rep_o["maps"][k]["hit_texels"] == rep_n["maps"][k]["hit_texels"]
                                              for k in rep_o["maps"])
            rows.append(row)
            print(json.dumps(row), flush=True)
    (work / "identity.json").write_text(json.dumps(rows, indent=1) + "\n")


def rss(a: argparse.Namespace) -> None:
    work = Path(a.work)
    work.mkdir(parents=True, exist_ok=True)
    mid, rel, frac = MODELS[2]
    high = RAW / rel
    mdir = work / mid
    mdir.mkdir(exist_ok=True)
    target = max(500, int(face_count(a.old, high) * frac))
    low = pb.prepare_low_mesh(Path(a.old), high, target, mdir, env=None)
    rows = []
    for maps in ["normal", "normal,color"]:
        for tag, cli in [("old", a.old), ("new", a.new)]:
            out = mdir / f"rss_{tag}_{maps.replace(',', '_')}"
            if out.exists():
                for f in out.iterdir():
                    f.unlink()
            cp = subprocess.run(["/usr/bin/time", "-v"] + CAP + [cli, "bake", "--high", str(high), "--low", str(low),
                                "-o", str(out), "--maps", maps, "--allow-open"], capture_output=True, text=True)
            if cp.returncode != 0:
                raise SystemExit(f"rss bake {tag} {maps}: exit {cp.returncode}\n{cp.stderr[-2000:]}")
            kb = int(re.search(r"Maximum resident set size \(kbytes\): (\d+)", cp.stderr).group(1))
            rep = json.loads((out / "bake_report.json").read_text())
            row = {"model": mid, "maps": maps, "cli": tag, "peak_rss_mb": round(kb / 1024, 1),
                   "high_heap_mb": round(rep["high_heap_bytes"] / 2**20, 1), "seconds": round(rep["seconds"], 2)}
            rows.append(row)
            print(json.dumps(row), flush=True)
        a_old = mdir / f"rss_old_{maps.replace(',', '_')}"
        a_new = mdir / f"rss_new_{maps.replace(',', '_')}"
        for n in files_of(a_old):
            same = (a_old / n).read_bytes() == (a_new / n).read_bytes()
            print(json.dumps({"maps": maps, "file": n, "identical": same}), flush=True)
    (work / "rss.json").write_text(json.dumps(rows, indent=1) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=["identity", "rss"])
    ap.add_argument("--old", required=True)
    ap.add_argument("--new", required=True)
    ap.add_argument("--work", required=True)
    a = ap.parse_args()
    {"identity": identity, "rss": rss}[a.what](a)


if __name__ == "__main__":
    main()
