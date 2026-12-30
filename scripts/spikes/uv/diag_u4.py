"""FYM-U4 diagnosis: why do fewer, larger charts bake WORSE (PSNR) than Smart UV / xatlas?

Per model and arm (ours / smart_uv / xatlas) at 1024^2: pack %, texels used, texel-density distribution over the
surface (texels per unit 3D area, area-weighted: mean, p5, p95, mean of the worst 5 % of area), angle / area
stretch, and, for textured models, WHERE the bake error sits (per-face error against the source texture,
bucketed by density quantile, by seam adjacency and by chart size).

Usage: python diag_u4.py --out DIR [--only a,b] [--ours-kwargs '{"pack_scale_mode":"area"}']
Arm UVs are cached under DIR/cache so later runs only recompute 'ours'.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from baselines import run_blender_smart_uv_batch, run_xatlas_uv
from mesh_io import sample_base_color_at_face_bary
from rebake_eval import rebake_texture_to_uv
from run_uv_spike import build_model_specs, load_spec_mesh, run_ours_uv_pipeline
from uv_common import build_edge_topology, compute_face_visibility, face_normals_areas
from uv_pack_metrics import evaluate_uv_layout

RES = 1024
BARY = np.array([[1 / 3, 1 / 3, 1 / 3], [.6, .2, .2], [.2, .6, .2], [.2, .2, .6], [.45, .45, .1], [.1, .45, .45], [.45, .1, .45]])


def density_stats(V, F, uv, res=RES):
    """Texels per unit 3D area per face (area weighted) -> mean, p5, p95, worst-5%-area mean, all as texels/unit^2 and rel to mean."""
    _, fa = face_normals_areas(V, F)
    d1 = uv[:, 1] - uv[:, 0]
    d2 = uv[:, 2] - uv[:, 0]
    a2 = 0.5 * np.abs(d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0]) * res * res
    dens = a2 / np.maximum(fa, 1e-18)  # texels per 3D area
    w = fa / fa.sum()
    o = np.argsort(dens)
    cdf = np.cumsum(w[o])
    def q(p):
        return float(dens[o[min(int(np.searchsorted(cdf, p)), len(o) - 1)]])
    mean = float(np.sum(w * dens))
    low = cdf <= 0.05
    worst = float(np.sum(w[o][low] * dens[o][low]) / max(w[o][low].sum(), 1e-18)) if low.any() else float(dens[o[0]])
    # texels over the surface = sum of UV area in texels
    return {"texels_sum": float(a2.sum()), "dens_mean_rel": 1.0, "dens_p5_rel": q(0.05) / mean, "dens_p95_rel": q(0.95) / mean,
            "dens_worst5_rel": worst / mean, "sqrt_dens_mean": float(np.sum(w * np.sqrt(dens)))}, dens


def face_error(mesh, uv, png, res=RES):
    """Per-face RMS error (0..1 sRGB) of the rebaked PNG against the source texture, 7 points per face."""
    img = np.asarray(Image.open(png).convert("RGB"), dtype=np.float64) / 255.0
    M = len(mesh.F)
    err = np.zeros(M)
    for b in BARY:
        fid = np.arange(M)
        bb = np.tile(b, (M, 1))
        ref = sample_base_color_at_face_bary(mesh, fid, bb)
        p = (bb[:, :, None] * uv).sum(axis=1)  # (M, 2)
        x = p[:, 0] * (res - 1)
        y = (1.0 - p[:, 1]) * (res - 1)
        x0 = np.clip(np.floor(x).astype(int), 0, res - 2)
        y0 = np.clip(np.floor(y).astype(int), 0, res - 2)
        fx = (x - x0)[:, None]
        fy = (y - y0)[:, None]
        c = (img[y0, x0] * (1 - fx) * (1 - fy) + img[y0, x0 + 1] * fx * (1 - fy) + img[y0 + 1, x0] * (1 - fx) * fy + img[y0 + 1, x0 + 1] * fx * fy)
        err += ((c - ref) ** 2).sum(axis=1) / 3.0
    return np.sqrt(err / len(BARY))


def error_buckets(V, F, ev, dens, err):
    _, fa = face_normals_areas(V, F)
    mse = lambda m: float(np.sum(fa[m] * err[m] ** 2) / max(fa[m].sum(), 1e-18)) if m.any() else float("nan")
    tot = float(np.sum(fa * err ** 2) / fa.sum())
    w = fa / fa.sum()
    o = np.argsort(dens)
    cdf = np.cumsum(w[o])
    lowmask = np.zeros(len(F), bool)
    lowmask[o[cdf <= 0.25]] = True  # lowest-density quarter of the surface
    tot_num = float(np.sum(fa * err ** 2))
    return {
        "mse_total": tot,
        "lowest_density_quarter_area_share_of_mse": float(np.sum(fa[lowmask] * err[lowmask] ** 2) / max(tot_num, 1e-18)),
        "mse_lowest_density_quarter": mse(lowmask),
        "mse_rest": mse(~lowmask),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--only", default="")
    ap.add_argument("--ours-kwargs", default="{}")
    ap.add_argument("--arms", default="ours,smart_uv,xatlas")
    ap.add_argument("--error-map", action="store_true")
    ap.add_argument("--fymesher-bin", type=Path, default=None)
    a = ap.parse_args()
    tmp = Path(os.environ.get("TMPDIR", "."))
    out = a.out
    cache = tmp / "diag_cache"
    out.mkdir(parents=True, exist_ok=True)
    cache.mkdir(parents=True, exist_ok=True)
    okw = json.loads(a.ours_kwargs)
    fbin = a.fymesher_bin or (Path(os.environ["FYMESHER_BIN"]) if "FYMESHER_BIN" in os.environ else tmp / "fymesher")
    if not fbin.is_file():
        fbin = None
    specs = build_model_specs()
    if a.only:
        want = set(a.only.split(","))
        specs = [s for s in specs if s["name"] in want]
    loaded = {}
    for s in specs:
        mesh, rings = load_spec_mesh(s, fymesher_bin=fbin, work_dir=tmp / "uv_work")
        topo = build_edge_topology(mesh.F)
        vc = cache / f"{s['name']}_vis.npy"
        if vc.exists():
            vis = np.load(vc)
        else:
            vis = compute_face_visibility(mesh.V, mesh.F, fymesher_bin=fbin, work_dir=tmp / "uv_work")
            np.save(vc, vis)
        loaded[s["name"]] = (s, mesh, rings, topo, vis)
    arms = a.arms.split(",")
    need = [n for n in loaded if not (cache / f"{n}_smart_uv.npy").exists()]
    if "smart_uv" in arms and need:
        res = run_blender_smart_uv_batch([(n, loaded[n][1].V, loaded[n][1].F) for n in need], tmp / "smart_uv")
        for n in need:
            np.save(cache / f"{n}_smart_uv.npy", res[n])
    rows = {}
    for name, (s, mesh, rings, topo, vis) in loaded.items():
        import time; t0 = time.time()
        pipe = run_ours_uv_pipeline(mesh, topo, vis, ring_landmarks=rings, fold=False, **okw)
        t_ours = time.time() - t0
        arm_uv = {"ours": pipe["pack_info"]["uv_corners"]}
        if "smart_uv" in arms:
            arm_uv["smart_uv"] = np.load(cache / f"{name}_smart_uv.npy")
        if "xatlas" in arms:
            xc = cache / f"{name}_xatlas.npy"
            if not xc.exists():
                np.save(xc, run_xatlas_uv(mesh.V, mesh.F, resolution=RES, padding=4))
            arm_uv["xatlas"] = np.load(xc)
        tex = pipe["tex_info"]
        rows[name] = {}
        for arm, uv in arm_uv.items():
            if arm not in arms:
                continue
            ev = pipe["eval"] if arm == "ours" else evaluate_uv_layout(mesh.V, mesh.F, uv, topo, vis, tex["color_edge_mask"], None)
            ds, dens = density_stats(mesh.V, mesh.F, uv)
            r = {"charts": ev["n_charts"], "seam": ev["seam_len_norm"], "pack_pct": ev["pack_eff_pct"], "ang": ev["angle_dist_mean"],
                 "area_p95": ev["area_dist_p95"], "td_cv": ev["td_cv"], "gap_px": ev["min_island_gap_px"], "ovl": ev["overlap_texels"],
                 "flips": ev["n_flipped_faces_strict"], "seconds": t_ours if arm == "ours" else 0.0, **ds}
            r["texels_per_occupied"] = r["texels_sum"] / max(ev["pack_eff_pct"] / 100.0 * RES * RES, 1.0)
            if a.error_map and mesh.has_texture:
                png = tmp / "diag_tex" / f"{name}_{arm}.png"
                rebake_texture_to_uv(mesh, uv, png, res=RES)
                err = face_error(mesh, uv, png)
                r.update(error_buckets(mesh.V, mesh.F, ev, dens, err))
            rows[name][arm] = r
            print(f"{name:16s} {arm:9s} ch={r['charts']:4d} seam={r['seam']:6.2f} pack={r['pack_pct']:5.1f}% texels={r['texels_sum']/1e3:7.0f}k "
                  f"dens p5={r['dens_p5_rel']:.2f} p95={r['dens_p95_rel']:.2f} worst5={r['dens_worst5_rel']:.2f} ang={r['ang']:.3f} a95={r['area_p95']:.2f} gap={r['gap_px']}"
                  + (f" proxyPSNR={-10*np.log10(max(r['mse_total'],1e-12)):.2f} lowQ-share={r['lowest_density_quarter_area_share_of_mse']:.2f}" if "mse_total" in r else ""), flush=True)
    (out / "diag.json").write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
