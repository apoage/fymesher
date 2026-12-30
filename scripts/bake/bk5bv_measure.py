#!/usr/bin/env python3
"""FYM-BK5bv: the default gutter change (16 px at size >= 1024, was 8) on public models, every map type.

Per (model, size) three bakes with ONE CLI (the branch's; `--margin-px 8` reproduces main's default bytes, checked
against main's CLI by `anchor`): `old` = --margin-px 8, `new` = default, `ref` = --margin-px 64 (wide-gutter reference).
Per map:
  hit / missed texels (report), gutter texels added (report), texels old != new, of them inside the UV interior;
  consistency: |old != new| == added(new) - added(old) (dilation writes only non-hit texels, rounds 1..8 identical)
  -> hit texels changed = |{old != new} intersect hit| = 0 when the consistency holds and hit counts are equal.
  Mip levels 1..4 (box 2x/4x/8x/16x): over the blocks that hold at least one UV-covered texel,
    err_x = max_c |mean(x) - mean(ref)| in 8-bit LSB units (x = old, new); max and mean over blocks, and the blocks
    where new is worse than old by more than `TOL`.
  Full-res: texels inside the UV interior that differ from ref (old vs new) -- the interior ray-miss fill.
Results: <work>/gutter.json + <work>/gutter.csv (one row per model x size x map). PNGs are deleted after the metrics
unless --keep (bake_report.json files stay).

    identity: python3 scripts/bake/bk5bv_measure.py gutter --cli <branch cli> --work $TMPDIR/gutter --sizes 1024,2048,4096
    anchor:   python3 scripts/bake/bk5bv_measure.py anchor --old <main cli> --new <branch cli> --work $TMPDIR/anchor
Every fymesher run: `timeout -s KILL 900 prlimit --as=12000000000`, one at a time. Public models only.
"""
from __future__ import annotations

import argparse
import csv
import json
import shutil
import struct
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "study"))
import bake_mem as bm  # noqa: E402
import parity_bk3 as pb  # noqa: E402

RAW = Path.home() / ".cache" / "fymesher-bench" / "raw"
# 4 of BK5b's models + 4 new: a scan, a CAD part, a game prop with alpha (alpha-MASK leaves), an organic one.
MODELS = [
    ("khr-traffic-cone", "pbr", "khr-traffic-cone/TrafficCone.glb", 0.10),
    ("khr-toy-car", "pbr", "khr-toy-car/ToyCar.glb", 0.10),
    ("si-shuttle-discovery", "scan", "si-shuttle-discovery/Orbiter_Space_Shuttle_OV-103_Discovery-150k-4096.glb", 0.06),
    ("rocker-arm", "cad", "rocker-arm/rocker-arm.obj", 0.10),
    ("si-helen-keller-bust", "scan", "si-helen-keller-bust/HK_NPG_75_16-150k-4096.glb", 0.06),
    ("quadwild300-gearbox", "cad", "quadwild300-gearbox/gearbox.obj", 0.10),
    ("khr-potted-plant", "alpha-prop", "khr-potted-plant/DiffuseTransmissionPlant.glb", 0.06),
    ("arena-instantmesh-nerdy-bear", "organic", "arena-instantmesh-nerdy-bear/a_nerdy_bear_wearing_glasses_and_a_bowtie.glb", 0.08),
]
ALL_MAPS = "normal,height,color,position,id,ao,bent_normal,thickness,curvature,metalrough,emission"
CAP = ["timeout", "-s", "KILL", "900", "prlimit", "--as=12000000000"]
TOL = 1.0  # 8-bit LSB: a block counts as 'worse' when err_new > err_old + TOL


def run(argv: list[str], label: str) -> subprocess.CompletedProcess:
    cp = subprocess.run(argv, capture_output=True, text=True)
    if cp.returncode != 0:
        raise SystemExit(f"{label}: exit {cp.returncode}\n{cp.stderr[-2000:]}")
    return cp


def face_count(cli: str, mesh: Path) -> int:
    cp = run(CAP + [cli, "info", str(mesh)], f"info {mesh.name}")
    return int(json.loads(cp.stdout)["topology"]["faces"])


def bake(cli: str, high: Path, low: Path, out: Path, extra: list[str]) -> float:
    if (out / "bake_report.json").is_file():
        rep = json.loads((out / "bake_report.json").read_text())
        return float(rep["seconds"])
    if out.exists():
        shutil.rmtree(out)
    t0 = time.perf_counter()
    run(CAP + [cli, "bake", "--high", str(high), "--low", str(low), "-o", str(out), "--allow-open", "--backend", "cpu"] + extra,
        f"bake {out.name}")
    return time.perf_counter() - t0


def img(p: Path) -> np.ndarray:
    """PNG as float64 (H, W, C), top row first (V-down), scaled to 8-bit units (v * 255 / max_value)."""
    src = np.asarray(Image.open(p))
    mx = 65535.0 if src.dtype == np.uint16 else 255.0
    a = src.astype(np.float64) * (255.0 / mx)
    return a if a.ndim == 3 else a[:, :, None]


def uv_cover_mask(glb_path: Path, size: int) -> np.ndarray:
    """Exact UV-covered texel mask (no erosion), top-down orientation; same reader as parity_bk3.glb_uv_interior_mask."""
    b = glb_path.read_bytes()
    jlen = struct.unpack_from("<I", b, 12)[0]
    g = json.loads(b[20:20 + jlen])
    bin_off = 20 + jlen + 8

    def read_acc(idx):
        acc = g["accessors"][idx]
        bv = g["bufferViews"][acc["bufferView"]]
        off = bin_off + bv.get("byteOffset", 0) + acc.get("byteOffset", 0)
        dt = {5121: np.uint8, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}[acc["componentType"]]
        cnt = acc["count"]
        k = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}[acc["type"]]
        return np.frombuffer(b, dtype=dt, count=cnt * k, offset=off).reshape(cnt, k)

    mask = np.zeros((size, size), dtype=bool)
    for mesh in g.get("meshes", []):
        for prim in mesh.get("primitives", []):
            attrs = prim.get("attributes", {})
            if "TEXCOORD_0" not in attrs:
                continue
            uv = read_acc(attrs["TEXCOORD_0"]).astype(np.float64)
            if "indices" in prim:
                ind = read_acc(prim["indices"]).ravel()
                tris_px = uv[ind.reshape(-1, 3)] * float(size)
            else:
                tris_px = uv.reshape(-1, 3, 2) * float(size)
            bm.raster_triangles(mask, tris_px)
    return mask


def box_mip(a: np.ndarray, level: int) -> np.ndarray:
    b = 1 << level
    h, w = a.shape[:2]
    if h % b or w % b:
        h, w = h - h % b, w - w % b
        a = a[:h, :w]
    return a.reshape(h // b, b, w // b, b, -1).mean(axis=(1, 3))


def block_has_uv(uv: np.ndarray, level: int) -> np.ndarray:
    return box_mip(uv.astype(np.float64), level)[:, :, 0] > 0.0


def map_metrics(o: Path, n: Path, r: Path, name: str, uv: np.ndarray, interior: np.ndarray,
                hit_mask: np.ndarray, dilated8: np.ndarray, rep: dict) -> dict:
    ro, rn, rr = (rep[k]["maps"][name] for k in ("old", "new", "ref"))
    row = {"map": name, "hit_texels_old_new_ref": [ro["hit_texels"], rn["hit_texels"], rr["hit_texels"]],
           "missed_texels_old_new_ref": [ro["missed_texels"], rn["missed_texels"], rr["missed_texels"]],
           "added_old_new_ref": [ro["gutter_texels_added"], rn["gutter_texels_added"], rr["gutter_texels_added"]],
           "seconds_old_new_ref": [round(ro["seconds"], 1), round(rn["seconds"], 1), round(rr["seconds"], 1)]}
    same_keys = ["bit_depth", "channels", "range", "midlevel", "scale", "observed_range"]
    row["report_meta_equal"] = all(ro.get(k) == rn.get(k) == rr.get(k) for k in same_keys)
    png = rn.get("png")
    if not png or not (o / png).is_file() or not (n / png).is_file() or not (r / png).is_file():
        row["note"] = "no png"
        return row
    io, inm, ir = img(o / png), img(n / png), img(r / png)
    d = np.any(io != inm, axis=2)
    dr_o = np.any(io != ir, axis=2)
    dr_n = np.any(inm != ir, axis=2)
    added_delta = rn["gutter_texels_added"] - ro["gutter_texels_added"]
    hit_changed = int((d & hit_mask).sum())
    r1_8_changed = int((d & dilated8).sum())
    row.update({
        "png": png,
        "diff_texels_old_vs_new": int(d.sum()),
        "hit_texels_changed": hit_changed,
        "round1_8_texels_changed": r1_8_changed,
        "diff_inside_uv_cover": int((d & uv).sum()),
        "diff_inside_uv_interior": int((d & interior).sum()),
        "diff_outside_uv_cover": int((d & ~uv).sum()),
        "added_delta_new_minus_old": added_delta,
        "consistent_diff_le_added_delta": int(d.sum()) <= added_delta and r1_8_changed == 0,
        "hit_texels_changed_bound": hit_changed,
        "hit_equal_all3": ro["hit_texels"] == rn["hit_texels"] == rr["hit_texels"],
    })
    # interior ray-miss fill: texels inside the UV cover that differ from the wide-gutter reference (full res)
    row["interior_differs_from_ref_old_new"] = [int((dr_o & uv).sum()), int((dr_n & uv).sum())]
    row["interior_differs_from_ref_old_new_deep"] = [int((dr_o & interior).sum()), int((dr_n & interior).sum())]
    mips = {}
    for lvl in (1, 2, 3, 4):
        blk = block_has_uv(uv, lvl)
        mo, mn, mr = box_mip(io, lvl), box_mip(inm, lvl), box_mip(ir, lvl)
        eo = np.abs(mo - mr).max(axis=2)[blk]
        en = np.abs(mn - mr).max(axis=2)[blk]
        worse = en > eo + TOL
        mips[f"mip{lvl}"] = {"blocks": int(blk.sum()), "max_old": round(float(eo.max()), 3), "max_new": round(float(en.max()), 3),
                             "mean_old": round(float(eo.mean()), 4), "mean_new": round(float(en.mean()), 4),
                             "worse_blocks": int(worse.sum()), "max_excess": round(float((en - eo).max()), 3),
                             "better_blocks": int((eo > en + TOL).sum())}
    row["mips"] = mips
    return row


def gutter(a: argparse.Namespace) -> None:
    work = Path(a.work).resolve()
    work.mkdir(parents=True, exist_ok=True)
    cli = str(Path(a.cli).resolve())
    sizes = [int(x) for x in a.sizes.split(",") if x]
    only = {x for x in a.only.split(",") if x}
    state = work / "gutter.json"
    saved = json.loads(state.read_text()) if state.is_file() else {}
    for mid, cat, rel, frac in MODELS:
        if only and mid not in only:
            continue
        high = RAW / rel
        mdir = work / mid
        if not (mdir / "low_uv.glb").is_file():
            target = max(800, int(face_count(cli, high) * frac))
            pb.prepare_low_mesh(Path(cli), high, target, mdir, env=None)
            print(f"[prep] {mid}: low -> {mdir / 'low_uv.glb'}", flush=True)
        low = mdir / "low_uv.glb"
        for sz in sizes:
            key = f"{mid}@{sz}"
            if key in saved and saved[key].get("done"):
                print(f"[cached] {key}", flush=True)
                continue
            rd = mdir / f"s{sz}"
            row = {"model": mid, "category": cat, "size": sz}
            t_zero = bake(cli, high, low, rd / "zero", ["--maps", "id", "--size", str(sz), "--margin-px", "0", "--no-glb"])
            t_old = bake(cli, high, low, rd / "old", ["--maps", ALL_MAPS, "--size", str(sz), "--rays", str(a.rays), "--margin-px", "8"])
            t_new = bake(cli, high, low, rd / "new", ["--maps", ALL_MAPS, "--size", str(sz), "--rays", str(a.rays)])
            t_ref = bake(cli, high, low, rd / "ref", ["--maps", ALL_MAPS, "--size", str(sz), "--rays", str(a.rays), "--margin-px", "64"])
            rep = {k: json.loads((rd / k / "bake_report.json").read_text()) for k in ("old", "new", "ref")}
            row["margin_px_old_new_ref"] = [rep[k]["margin_px"] for k in ("old", "new", "ref")]
            row["seconds_old_new_ref"] = [round(t_old, 1), round(t_new, 1), round(t_ref, 1)]
            row["seconds_zero_id"] = round(t_zero, 1)
            names = list(rep["old"]["maps"].keys())
            assert names == list(rep["new"]["maps"].keys()) == list(rep["ref"]["maps"].keys()), (names, list(rep["new"]["maps"]))
            uv = uv_cover_mask(low, sz)
            from scipy.ndimage import binary_dilation, binary_erosion
            interior = binary_erosion(uv, iterations=1)
            hit_mask = np.any(np.asarray(Image.open(rd / "zero" / "id.png")) > 0, axis=2)
            assert int(hit_mask.sum()) >= rep["new"]["maps"]["id"]["hit_texels"], (int(hit_mask.sum()), rep["new"]["maps"]["id"]["hit_texels"])
            dilated8 = binary_dilation(hit_mask, structure=np.ones((3, 3), dtype=bool), iterations=8)
            row["uv_covered_texels"] = int(uv.sum())
            row["hit_total_texels"] = int(hit_mask.sum())
            maps = {}
            for name in names:
                png = rep["new"]["maps"][name].get("png")
                maps[name] = (map_metrics(rd / "old", rd / "new", rd / "ref", name, uv, interior, hit_mask, dilated8, rep)
                              if png else {"map": name, "note": "no png"})
                del png
            row["maps"] = maps
            saved[key] = row
            state.write_text(json.dumps(saved, indent=1) + "\n")
            # summary line
            worst = {m: (v["mips"]["mip4"]["max_old"], v["mips"]["mip4"]["max_new"], v["mips"]["mip4"]["worse_blocks"]) for m, v in maps.items() if "mips" in v}
            row["done"] = True
            saved[key] = row
            state.write_text(json.dumps(saved, indent=1) + "\n")
            print(f"[row] {key} margin={row['margin_px_old_new_ref']} s={row['seconds_old_new_ref']} "
                  f"hit_changed_sum={sum(v.get('hit_texels_changed', 0) for v in maps.values())} "
                  f"r1_8_changed_sum={sum(v.get('round1_8_texels_changed', 0) for v in maps.values())} "
                  f"consistent={all(v.get('consistent_diff_le_added_delta', True) for v in maps.values())} "
                  f"mip4 max(old,new,worse) per map: {worst}", flush=True)
            if not a.keep:
                for k in ("zero", "old", "new", "ref"):
                    for pat in ("*.png", "*.glb"):
                        for f in (rd / k).glob(pat):
                            f.unlink()
    rows = []
    for k in sorted(saved):
        r = saved[k]
        if not r.get("done"):
            continue
        for m, v in r["maps"].items():
            if "mips" not in v:
                continue
            flat = {"model": r["model"], "category": r["category"], "size": r["size"], "map": m,
                    "hit": v["hit_texels_old_new_ref"][0], "missed": v["missed_texels_old_new_ref"][0],
                    "added_old": v["added_old_new_ref"][0], "added_new": v["added_old_new_ref"][1], "added_ref": v["added_old_new_ref"][2],
                    "diff_old_new": v["diff_texels_old_vs_new"], "diff_interior": v["diff_inside_uv_interior"],
                    "consistent": v["consistent_diff_le_added_delta"], "hit_changed": v["hit_texels_changed"],
                    "r1_8_changed": v["round1_8_texels_changed"]}
            for lvl in (1, 2, 3, 4):
                mm = v["mips"][f"mip{lvl}"]
                flat.update({f"m{lvl}_max_old": mm["max_old"], f"m{lvl}_max_new": mm["max_new"], f"m{lvl}_mean_old": mm["mean_old"],
                             f"m{lvl}_mean_new": mm["mean_new"], f"m{lvl}_worse": mm["worse_blocks"], f"m{lvl}_maxexcess": mm["max_excess"]})
            rows.append(flat)
    if rows:
        cols = list(rows[0].keys())
        with open(work / "gutter.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=cols)
            w.writeheader()
            w.writerows(rows)
        print(f"[done] {len(rows)} rows -> {work / 'gutter.csv'}", flush=True)


def anchor(a: argparse.Namespace) -> None:
    """main's CLI default (8 px) vs the branch's CLI with --margin-px 8 and default: file identity at 1024 and 4096."""
    work = Path(a.work).resolve()
    work.mkdir(parents=True, exist_ok=True)
    only = {x for x in a.only.split(",") if x}
    state = work / "anchor.json"
    out = json.loads(state.read_text()) if state.is_file() else []
    done_pairs = {(r["model"], r["size"]) for r in out}
    for mid, _cat, rel, frac in MODELS:
        if mid not in ("khr-traffic-cone", "si-shuttle-discovery", "khr-potted-plant"):
            continue
        if only and mid not in only:
            continue
        high = RAW / rel
        mdir = work / mid
        if not (mdir / "low_uv.glb").is_file():
            target = max(800, int(face_count(a.old, high) * frac))
            pb.prepare_low_mesh(Path(a.old), high, target, mdir, env=None)
        low = mdir / "low_uv.glb"
        for sz in (1024, 4096):
            if (mid, sz) in done_pairs:
                print(f"[cached] anchor {mid}@{sz}", flush=True)
                continue
            d = mdir / f"a{sz}"
            bake(a.old, high, low, d / "main", ["--maps", ALL_MAPS, "--size", str(sz), "--rays", "16"])
            bake(a.new, high, low, d / "b8", ["--maps", ALL_MAPS, "--size", str(sz), "--rays", "16", "--margin-px", "8"])
            bake(a.new, high, low, d / "bdef", ["--maps", ALL_MAPS, "--size", str(sz), "--rays", "16"])
            for pair in (("main", "b8"), ("main", "bdef")):
                names = sorted(f.name for f in (d / pair[0]).iterdir() if f.suffix in (".png", ".glb"))
                same = [n for n in names if (d / pair[0] / n).read_bytes() == (d / pair[1] / n).read_bytes()]
                r = {"model": mid, "size": sz, "pair": list(pair), "files": len(names), "identical": len(same),
                     "differing": [n for n in names if n not in same]}
                out.append(r)
                print(json.dumps(r), flush=True)
            state.write_text(json.dumps(out, indent=1) + "\n")
            if not a.keep:
                for k in ("main", "b8", "bdef"):
                    for pat in ("*.png", "*.glb"):
                        for f in (d / k).glob(pat):
                            f.unlink()
    state.write_text(json.dumps(out, indent=1) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=["gutter", "anchor"])
    ap.add_argument("--cli", help="branch CLI")
    ap.add_argument("--old", help="main CLI")
    ap.add_argument("--new", help="branch CLI")
    ap.add_argument("--work", required=True)
    ap.add_argument("--sizes", default="1024,2048,4096")
    ap.add_argument("--rays", default="16")
    ap.add_argument("--only", default="")
    ap.add_argument("--keep", action="store_true")
    a = ap.parse_args()
    {"gutter": gutter, "anchor": anchor}[a.what](a)


if __name__ == "__main__":
    main()
