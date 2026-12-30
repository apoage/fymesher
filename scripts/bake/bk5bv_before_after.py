#!/usr/bin/env python3
"""FYM-BK5bv: before/after of the two 'intended' output changes of FYM-BK5 on public models.

  udim:   a UDIM low (one half of the islands on 1001, the other on 1002) baked `--udim --maps height` with main's CLI
          and the branch's CLI (default = global scale; `--height-range tile` = per-tile). Per tile: raw observed range
          (report), the scale(s) a user can read, and the decoded height range over hit texels when decoding every tile
          with the DOCUMENTED scale (`maps.height.scale`; `maps.height.tiles.<id>.scale` in tile mode).
  alpha:  khr-potted-plant (alpha-MASK leaves) `--maps ao,bent_normal,thickness,color`: main vs branch, and a
          'no MASK primitives' high as the reference for what a fully cut-out leaf must not do. Counts + mean / max
          deltas over the hit texels that changed; PNG crops of the changed region.

    python3 scripts/bake/bk5bv_measure.py udim --old <main cli> --new <branch cli> --work $TMPDIR/udim [--only id,id]
    python3 scripts/bake/bk5bv_measure.py alpha --old <main cli> --new <branch cli> --work $TMPDIR/alpha
Every fymesher run: `timeout -s KILL 900 prlimit --as=12000000000`, one at a time. Public models only.
"""
from __future__ import annotations

import argparse
import json
import shutil
import struct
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
UDIM_MODELS = [("khr-traffic-cone", "khr-traffic-cone/TrafficCone.glb", 0.10),
               ("khr-toy-car", "khr-toy-car/ToyCar.glb", 0.10),
               ("rocker-arm", "rocker-arm/rocker-arm.obj", 0.10)]
ALPHA_MODELS = [("khr-potted-plant", "khr-potted-plant/DiffuseTransmissionPlant.glb", 0.06),
                ("khr-glass-vase-flowers", "khr-glass-vase-flowers/GlassVaseFlowers.glb", 0.08)]
CAP = ["timeout", "-s", "KILL", "900", "prlimit", "--as=12000000000"]


def run(argv, label):
    cp = subprocess.run(argv, capture_output=True, text=True)
    if cp.returncode != 0:
        raise SystemExit(f"{label}: exit {cp.returncode}\n{cp.stderr[-2000:]}")
    return cp


def face_count(cli, mesh):
    cp = run(CAP + [cli, "info", str(mesh)], f"info {mesh.name}")
    return int(json.loads(cp.stdout)["topology"]["faces"])


def bake(cli, high, low, out, extra):
    if (out / "bake_report.json").is_file():
        return
    if out.exists():
        shutil.rmtree(out)
    run(CAP + [cli, "bake", "--high", str(high), "--low", str(low), "-o", str(out), "--allow-open", "--backend", "cpu"] + extra,
        f"bake {out.name}")


# ---------------------------------------------------------------------------------------------- GLB helpers

def glb_parse(p: Path):
    b = p.read_bytes()
    jlen = struct.unpack_from("<I", b, 12)[0]
    g = json.loads(b[20:20 + jlen])
    bin_off = 20 + jlen + 8
    return g, b[bin_off:]


def glb_pack(g: dict, bin_: bytes, p: Path) -> None:
    js = json.dumps(g, separators=(",", ":")).encode()
    js += b" " * (-len(js) % 4)
    bin_ = bin_ + b"\0" * (-len(bin_) % 4)
    total = 12 + 8 + len(js) + (8 + len(bin_) if bin_ else 0)
    with open(p, "wb") as f:
        f.write(struct.pack("<III", 0x46546C67, 2, total))
        f.write(struct.pack("<II", len(js), 0x4E4F534A))
        f.write(js)
        if bin_:
            f.write(struct.pack("<II", len(bin_), 0x004E4942))
            f.write(bin_)


def read_acc(g, bin_, idx):
    acc = g["accessors"][idx]
    bv = g["bufferViews"][acc["bufferView"]]
    off = bv.get("byteOffset", 0) + acc.get("byteOffset", 0)
    dt = {5121: np.uint8, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}[acc["componentType"]]
    cnt = acc["count"]
    k = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}[acc["type"]]
    return np.frombuffer(bin_, dtype=dt, count=cnt * k, offset=off).reshape(cnt, k), dt, off


def uv_area(tris_uv: np.ndarray) -> np.ndarray:
    """UV area of every triangle (rows of `tris_uv`: (n, 3, 2))."""
    a = tris_uv[:, 1] - tris_uv[:, 0]
    b = tris_uv[:, 2] - tris_uv[:, 0]
    return 0.5 * np.abs(a[:, 0].astype(np.float64) * b[:, 1] - a[:, 1] * b[:, 0].astype(np.float64))


def make_udim_low(low: Path, out: Path, u_split: float | None) -> dict:
    """Move every triangle whose UV centroid u >= u_split (default: the largest gap in [0.3, 0.7]) to UDIM 1002.

    Every indexed primitive is DE-INDEXED (each attribute gathered through `indices`, `indices` dropped: per-corner
    attributes, valid glTF) so the shift is per corner: a vertex shared by triangles on both sides is not distorted.
    New accessors are appended to BIN (4-byte aligned buffer views)."""
    g, bin_ = glb_parse(low)
    bin_ = bytearray(bin_)
    moved = straddle = prims = 0
    moved_area = total_area = 0.0
    split = u_split

    def append(raw: bytes, component_type: int, count: int, typ: str, min_max: tuple[list[float], list[float]] | None = None) -> int:
        while len(bin_) % 4:
            bin_.append(0)
        off = len(bin_)
        bin_.extend(raw)
        g["bufferViews"].append({"buffer": 0, "byteOffset": off, "byteLength": len(raw)})
        acc_obj = {"bufferView": len(g["bufferViews"]) - 1, "componentType": component_type, "count": count, "type": typ}
        if min_max is not None:
            acc_obj["min"], acc_obj["max"] = min_max
        g["accessors"].append(acc_obj)
        return len(g["accessors"]) - 1

    for mesh in g["meshes"]:
        for prim in mesh["primitives"]:
            if "TEXCOORD_0" not in prim["attributes"]:
                continue
            prims += 1
            if "indices" in prim:
                ind = read_acc(g, bin_, prim["indices"])[0].ravel().astype(np.int64)
                corner = {k: read_acc(g, bin_, i)[0][ind] for k, i in prim["attributes"].items()}
            else:
                corner = {k: read_acc(g, bin_, i)[0] for k, i in prim["attributes"].items()}
            cuv = corner["TEXCOORD_0"].reshape(-1, 3, 2)
            cent = cuv[:, :, 0].astype(np.float64).mean(axis=1)
            # UV islands: triangles sharing a UV corner (welded by position) are one island; whole islands move
            u_pts, w = np.unique(np.round(cuv.reshape(-1, 2).astype(np.float64), 6), axis=0, return_inverse=True)
            w = w.reshape(-1, 3)
            parent = list(range(len(u_pts)))

            def find(x):
                while parent[x] != x:
                    parent[x] = parent[parent[x]]
                    x = parent[x]
                return x

            for a, b, c in w:
                for y in (b, c):
                    ra, rb = find(int(a)), find(int(y))
                    if ra != rb:
                        parent[ra] = rb
            roots = np.array([find(int(a)) for a in w[:, 0]])
            _, island = np.unique(roots, return_inverse=True)
            n_isl = int(island.max()) + 1
            iu = np.bincount(island, weights=cent, minlength=n_isl) / np.maximum(1, np.bincount(island, minlength=n_isl))
            if split is None:
                # balance: move the islands with the largest centroid u until ~half of the UV area is on 1002
                order = np.argsort(iu)
                area = np.bincount(island, weights=uv_area(cuv), minlength=n_isl)
                cum = np.cumsum(area[order]) / max(1e-12, area.sum())
                k = int(np.searchsorted(cum, 0.5))
                k = min(max(k, 1), n_isl - 1) if n_isl > 1 else 0
                split = float((iu[order[k - 1]] + iu[order[k]]) / 2) if n_isl > 1 else 0.5
            sel = iu[island] >= split
            straddle += int(((cuv[:, :, 0].min(axis=1) < split) & (cuv[:, :, 0].max(axis=1) >= split)).sum())
            cuv = corner["TEXCOORD_0"].reshape(-1, 3, 2).copy()
            cuv[sel, :, 0] += np.asarray(1.0, dtype=cuv.dtype)
            corner["TEXCOORD_0"] = cuv.reshape(-1, 2)
            for k, arr in corner.items():
                comp = {np.dtype(np.uint8): 5121, np.dtype(np.uint16): 5123, np.dtype(np.uint32): 5125, np.dtype(np.float32): 5126}[arr.dtype]
                typ = {1: "SCALAR", 2: "VEC2", 3: "VEC3", 4: "VEC4"}[arr.shape[1]]
                mm = ([float(x) for x in arr.min(axis=0)], [float(x) for x in arr.max(axis=0)]) if k == "POSITION" else None
                prim["attributes"][k] = append(np.ascontiguousarray(arr).tobytes(), comp, len(arr), typ, mm)
            prim.pop("indices", None)
            prim.pop("mode", None)
            moved += int(sel.sum())
            moved_area += float(uv_area(cuv)[sel].sum())
            total_area += float(uv_area(cuv).sum())
    g["buffers"][0]["byteLength"] = len(bin_)
    glb_pack(g, bytes(bin_), out)
    return {"primitives": prims, "islands": n_isl, "moved_tris": moved, "moved_uv_area_share": round(moved_area / max(1e-12, total_area), 4),
            "straddling_tris": straddle, "u_split": split}


def drop_mask_primitives(high: Path, out: Path) -> dict:
    """Copy of the GLB without the primitives whose material has alphaMode MASK."""
    g, bin_ = glb_parse(high)
    mats = g.get("materials", [])
    mask = {i for i, m in enumerate(mats) if m.get("alphaMode") == "MASK"}
    dropped = kept = 0
    for mesh in g["meshes"]:
        prims = mesh["primitives"]
        keep = [p for p in prims if p.get("material") not in mask]
        dropped += len(prims) - len(keep)
        kept += len(keep)
        mesh["primitives"] = keep
    # drop meshes left without primitives; remap node.mesh to the new mesh indices (a node of a dropped mesh loses it)
    old_meshes = g["meshes"]
    new_indices = [i for i, m in enumerate(old_meshes) if m["primitives"]]
    g["meshes"] = [old_meshes[i] for i in new_indices]
    remap = {i: n for n, i in enumerate(new_indices)}
    for n in g.get("nodes", []):
        if "mesh" in n:
            if n["mesh"] in remap:
                n["mesh"] = remap[n["mesh"]]
            else:
                del n["mesh"]
    glb_pack(g, bin_, out)
    return {"mask_materials": sorted(mask), "dropped_primitives": dropped, "kept_primitives": kept,
            "meshes_before_after": [len(old_meshes), len(g["meshes"])]}


# ---------------------------------------------------------------------------------------------- udim

def udim(a: argparse.Namespace) -> None:
    work = Path(a.work).resolve()
    work.mkdir(parents=True, exist_ok=True)
    only = {x for x in a.only.split(",") if x}
    rows = []
    for mid, rel, frac in UDIM_MODELS:
        if only and mid not in only:
            continue
        high = RAW / rel
        mdir = work / mid
        if not (mdir / "low_uv.glb").is_file():
            target = max(800, int(face_count(a.new, high) * frac))
            pb.prepare_low_mesh(Path(a.new), high, target, mdir, env=None)
        if not (mdir / "low_udim.glb").is_file():
            info = make_udim_low(mdir / "low_uv.glb", mdir / "low_udim.glb", None)
            print(f"[udim-low] {mid}: {info}", flush=True)
        low = mdir / "low_udim.glb"
        bake(a.new, high, low, mdir / "hitmask", ["--maps", "id", "--size", "1024", "--udim", "--margin-px", "0", "--no-glb"])
        variants = {"main_default": (a.old, []), "branch_default": (a.new, []), "branch_tile": (a.new, ["--height-range", "tile"])}
        for v, (cli, extra) in variants.items():
            bake(cli, high, low, mdir / v, ["--maps", "height", "--size", "1024", "--udim"] + extra)
        reps = {v: json.loads((mdir / v / "bake_report.json").read_text()) for v in variants}
        tiles = sorted({p.name.split(".")[1] for p in (mdir / "branch_default").glob("height.*.png")})
        for v in variants:
            hm = reps[v]["maps"]["height"]
            doc_scale = hm.get("scale")
            mid_ = hm.get("midlevel", 0.5)
            row = {"model": mid, "cli": v, "range_mode": hm.get("range_mode"), "doc_scale": doc_scale, "doc_midlevel": mid_,
                   "range": hm["range"], "observed_range": hm.get("observed_range"), "tiles_reported": sorted((hm.get("tiles") or {}).keys())}
            per_tile = {}
            for t in tiles:
                p = mdir / v / f"height.{t}.png"
                if not p.is_file():
                    per_tile[t] = {"missing": True}
                    continue
                img = np.asarray(Image.open(p)).astype(np.float64)
                if img.ndim == 3:
                    img = img[..., 0]
                v01 = img / 65535.0
                tr = (hm.get("tiles") or {}).get(t)
                obs = tr["observed_range"] if tr else None
                id_p = mdir / "hitmask" / f"id.{t}.png"
                if id_p.is_file():
                    hit = np.any(np.asarray(Image.open(id_p)) > 0, axis=2)
                else:
                    hit = np.abs(img - 32768.0) > 0.5
                h_doc = ((v01 - mid_) * doc_scale) if doc_scale is not None else None
                per_tile[t] = {
                    "hit_texels": int(hit.sum()),
                    "decoded_with_doc_scale_min_max": ([round(float(h_doc[hit].min()), 6), round(float(h_doc[hit].max()), 6)]
                                                       if (h_doc is not None and hit.any()) else None),
                    "tile_scale_reported": tr["scale"] if tr else None,
                    "observed_range_raw": obs,
                    "hit_texels_report": reps[v]["maps"]["height"]["hit_texels"],
                }
                if tr is not None:
                    t_mid = tr.get("midlevel", mid_)
                    h_tile = (v01 - t_mid) * tr["scale"]
                    per_tile[t]["decoded_with_tile_scale_min_max"] = [round(float(h_tile[hit].min()), 6), round(float(h_tile[hit].max()), 6)] if hit.any() else None
            row["per_tile"] = per_tile
            rows.append(row)
            print(json.dumps(row), flush=True)
    (work / "udim.json").write_text(json.dumps(rows, indent=1) + "\n")


# ---------------------------------------------------------------------------------------------- alpha

def load(p: Path) -> np.ndarray:
    src = np.asarray(Image.open(p))
    mx = 65535.0 if src.dtype == np.uint16 else 255.0
    x = src.astype(np.float64) / mx
    return x if x.ndim == 3 else x[:, :, None]


def alpha(a: argparse.Namespace) -> None:
    work = Path(a.work).resolve()
    work.mkdir(parents=True, exist_ok=True)
    only = {x for x in a.only.split(",") if x}
    maps = ["ao", "bent_normal", "thickness", "color"]
    rows = []
    for mid, rel, frac in ALPHA_MODELS:
        if only and mid not in only:
            continue
        high = RAW / rel
        mdir = work / mid
        if not (mdir / "low_uv.glb").is_file():
            target = max(800, int(face_count(a.new, high) * frac))
            pb.prepare_low_mesh(Path(a.new), high, target, mdir, env=None)
        low = mdir / "low_uv.glb"
        nomask = mdir / f"{mid}-no-mask-prims.glb"
        if not nomask.is_file():
            print(f"[no-mask] {mid}: {drop_mask_primitives(high, nomask)}", flush=True)
        bake(a.old, high, low, mdir / "main", ["--maps", ",".join(maps), "--size", "1024", "--rays", "64"])
        bake(a.new, high, low, mdir / "branch", ["--maps", ",".join(maps), "--size", "1024", "--rays", "64"])
        bake(a.new, nomask, low, mdir / "nomask", ["--maps", ",".join(maps), "--size", "1024", "--rays", "64"])
        rep_m = json.loads((mdir / "main" / "bake_report.json").read_text())
        rep_b = json.loads((mdir / "branch" / "bake_report.json").read_text())
        rep_n = json.loads((mdir / "nomask" / "bake_report.json").read_text())
        row = {"model": mid, "hit_texels_main_branch_nomask": {m: [rep_m["maps"][m]["hit_texels"], rep_b["maps"][m]["hit_texels"], rep_n["maps"][m]["hit_texels"]] for m in maps}}
        per = {}
        for m in ("ao", "bent_normal", "thickness"):
            im, ib, inm = load(mdir / "main" / f"{m}.png"), load(mdir / "branch" / f"{m}.png"), load(mdir / "nomask" / f"{m}.png")
            ch = im.shape[2]
            dm = np.abs(im - ib).max(axis=2)
            changed = dm > 0
            # hit texels only: the bake report has no mask; a texel whose value differs is a hit texel of a hemisphere map
            # only if it is not constant-fill; use the union of non-constant regions: approximate with 'branch != main'.
            # Distance to the no-MASK reference over the changed texels, before and after.
            d_before = np.abs(im - inm).max(axis=2)[changed]
            d_after = np.abs(ib - inm).max(axis=2)[changed]
            per[m] = {
                "changed_texels": int(changed.sum()),
                "changed_pct_of_hit": round(100.0 * changed.sum() / max(1, rep_b["maps"][m]["hit_texels"]), 3),
                "delta_main_branch_mean_max": [round(float(dm[changed].mean()), 5) if changed.any() else 0.0, round(float(dm[changed].max()), 5) if changed.any() else 0.0],
                "dist_to_nomask_mean_before_after": [round(float(d_before.mean()), 5) if changed.any() else None, round(float(d_after.mean()), 5) if changed.any() else None],
                "dist_to_nomask_mean_all_before_after": [round(float(np.abs(im - inm).max(axis=2).mean()), 5), round(float(np.abs(ib - inm).max(axis=2).mean()), 5)],
                "main_mean_branch_mean_nomask_mean": [round(float(im[..., 0].mean()), 5), round(float(ib[..., 0].mean()), 5), round(float(inm[..., 0].mean()), 5)],
            }
            # crop around the changed region (before / after / reference), V-down top row first
            ys, xs = np.nonzero(changed)
            if len(ys):
                y0, y1 = int(ys.min()), int(ys.max()) + 1
                x0, x1 = int(xs.min()), int(xs.max()) + 1
                h = min(512, y1 - y0)
                w = min(512, x1 - x0)
                cy, cx = (y0 + y1) // 2, (x0 + x1) // 2
                box = (max(0, cx - w // 2), max(0, cy - h // 2), max(0, cx - w // 2) + w, max(0, cy - h // 2) + h)
                def to_rgb_crop(x: np.ndarray) -> Image.Image:
                    sub = np.clip(x[box[1]:box[3], box[0]:box[2]], 0.0, 1.0)
                    rgb = np.repeat(sub, 3, axis=2) if sub.shape[2] == 1 else sub[..., :3]
                    return Image.fromarray((rgb * 255.0).round().astype(np.uint8), mode="RGB").resize((256, 256), Image.Resampling.NEAREST)

                crops = [to_rgb_crop(x) for x in (im, ib, inm)]
                sheet = Image.new("RGB", (256 * 3 + 8, 256), (255, 255, 255))
                for i, c in enumerate(crops):
                    sheet.paste(c, (i * (256 + 4), 0))
                outp = mdir / f"{m}_main_branch_nomask.png"
                sheet.save(outp)
                per[m]["crop_png"] = str(outp)
                per[m]["crop_box_xyxy"] = list(box)
        row["maps"] = per
        rows.append(row)
        print(json.dumps(row), flush=True)
    (work / "alpha.json").write_text(json.dumps(rows, indent=1) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=["udim", "alpha"])
    ap.add_argument("--old", required=True, help="main CLI")
    ap.add_argument("--new", required=True, help="branch CLI")
    ap.add_argument("--work", required=True)
    ap.add_argument("--only", default="")
    a = ap.parse_args()
    {"udim": udim, "alpha": alpha}[a.what](a)


if __name__ == "__main__":
    main()
