#!/usr/bin/env python3
"""FYM-Q7bv second-model validation & attack runner for FYM-Q7 + FYM-Q7b.

Subcommands:
  table-a      Run 16 pre-registered models x 2 budgets x 3 vertex renumberings on main vs branch
  summary-a    Compute medians, ranges, 1 dB default-rule verdict, and Markdown Table A
  investigate  Run Item C (buddha 10000 s42), Item D (squirrel 1500, bunny 20000), and Attacks B(1)-B(8)

Rules enforced:
  - One subprocess at a time, foreground only, bounded loops.
  - Every fymesher call wrapped in `timeout -s KILL <N> prlimit --as=12000000000`.
  - Checks 1-min load average before batches (`<= 24`, else sleeps 120s up to 30 times).
  - Never touches /tmp; uses --work under $TMPDIR.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
PREREG_PATH = HERE / "preregistered_16.json"

ONE_DB_FACTOR = 10.0 ** (1.0 / 20.0)  # 1.1220184543019633
TIE_DB = 0.2
HINT_SUBSTR = "quad: hint: the working copy is a thin double-walled shell"

# 8 models saved for out/quads_v05/view/Q7bv.blend + contact sheet (incl. all 4 thin_or_double_walled)
VIEW_MODELS = {
    "quadwild300-bracketinches",
    "t10k-34785-spiral-bevel-gear",
    "crane-blub",
    "arena-spar3d-fox",
    "gso-tag-dishtowel-green",
    "arena-trellis-bowl",
    "arena-sf3d-tshirt",
    "ph-anthurium-botany-01",
    "double_shell_00__clean",
    "double_shell_04__gen",
}


def check_load(max_load: float = 24.0) -> None:
    for _ in range(30):
        load1 = os.getloadavg()[0]
        if load1 <= max_load:
            return
        print(f"[load] 1-min load {load1:.2f} > {max_load}, sleeping 120s...", flush=True)
        time.sleep(120)


def save_json(path: Path, doc: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_text(json.dumps(doc, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    tmp.replace(path)


def sha256_file(path: Path) -> str | None:
    if not path.is_file():
        return None
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run_cli(
    cli: Path,
    args: list[str],
    timeout_s: int = 900,
    env_extra: dict[str, str] | None = None,
) -> tuple[int, str, str, float]:
    env = dict(os.environ)
    env.setdefault("RAYON_NUM_THREADS", "4")
    env.setdefault("OMP_NUM_THREADS", "4")
    if env_extra:
        env.update(env_extra)
    cmd = [
        "timeout",
        "-s",
        "KILL",
        str(timeout_s),
        "prlimit",
        "--as=12000000000",
        str(cli),
    ] + [str(a) for a in args]
    t0 = time.monotonic()
    r = subprocess.run(
        cmd,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        env=env,
    )
    wall = time.monotonic() - t0
    return r.returncode, r.stdout, r.stderr, wall


def load_raw_exact_dedup(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Load .obj/.glb/.gltf/.ply into float64 (V, F) and weld only bit-identical (x, y, z) triples."""
    suf = path.suffix.lower()
    if suf == ".obj":
        vs: list[tuple[float, float, float]] = []
        fs: list[tuple[int, int, int]] = []
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            for line in f:
                if line.startswith("v "):
                    p = line.split()
                    if len(p) >= 4:
                        vs.append((float(p[1]), float(p[2]), float(p[3])))
                elif line.startswith("f "):
                    toks = line.split()[1:]
                    if len(toks) < 3:
                        continue
                    nv = len(vs)
                    idx = []
                    for tok in toks:
                        vi = int(tok.split("/")[0])
                        idx.append(vi - 1 if vi > 0 else nv + vi)
                    for k in range(1, len(idx) - 1):
                        fs.append((idx[0], idx[k], idx[k + 1]))
        V = np.asarray(vs, dtype=np.float64)
        F = np.asarray(fs, dtype=np.int64)
    else:
        import trimesh
        from trimesh.resolvers import FilePathResolver

        loaded = trimesh.load(
            path,
            force="mesh",
            process=False,
            resolver=FilePathResolver(path, allow_anywhere=True),
        )
        if isinstance(loaded, trimesh.Scene):
            loaded = loaded.dump(concatenate=True)
        V = np.asarray(loaded.vertices, dtype=np.float64)
        F = np.asarray(loaded.faces, dtype=np.int64)

    if len(V) == 0 or len(F) == 0:
        return V, F
    # Bit-exact dedup preserving first-seen vertex order (as fymesher load(input, 0.0) does)
    seen: dict[tuple[int, int, int], int] = {}
    uniq_v: list[np.ndarray] = []
    remap = np.empty(len(V), dtype=np.int64)
    vb = V.view(np.uint64)
    for i in range(len(V)):
        key = (int(vb[i, 0]), int(vb[i, 1]), int(vb[i, 2]))
        j = seen.get(key)
        if j is None:
            j = len(uniq_v)
            seen[key] = j
            uniq_v.append(V[i])
        remap[i] = j
    Vn = np.asarray(uniq_v, dtype=np.float64)
    Fn = remap[F]
    return Vn, Fn


def write_ascii_ply_f64(path: Path, V: np.ndarray, F: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "ply\n",
        "format ascii 1.0\n",
        f"element vertex {len(V)}\n",
        "property double x\n",
        "property double y\n",
        "property double z\n",
        f"element face {len(F)}\n",
        "property list uchar int vertex_indices\n",
        "end_header\n",
    ]
    with open(path, "w", encoding="ascii") as out:
        out.writelines(lines)
        for x, y, z in V:
            out.write(f"{repr(float(x))} {repr(float(y))} {repr(float(z))}\n")
        for a, b, c in F:
            out.write(f"3 {int(a)} {int(b)} {int(c)}\n")


def permute_mesh(V: np.ndarray, F: np.ndarray, seed: int) -> tuple[np.ndarray, np.ndarray]:
    nv = len(V)
    order = list(range(nv))
    random.Random(seed).shuffle(order)
    # order[new_idx] = old_idx
    perm = np.asarray(order, dtype=np.int64)
    inv = np.empty(nv, dtype=np.int64)
    inv[perm] = np.arange(nv, dtype=np.int64)
    return V[perm], inv[F]


def read_poly_obj_edges(path: Path) -> tuple[np.ndarray, list[list[int]]]:
    vs: list[tuple[float, float, float]] = []
    polys: list[list[int]] = []
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            if line.startswith("v "):
                p = line.split()
                vs.append((float(p[1]), float(p[2]), float(p[3])))
            elif line.startswith("f "):
                toks = line.split()[1:]
                nv = len(vs)
                polys.append([int(t.split("/")[0]) - 1 if int(t.split("/")[0]) > 0 else nv + int(t.split("/")[0]) for t in toks])
    return np.asarray(vs, dtype=np.float64), polys


def input_sharp_edge_samples(V: np.ndarray, F: np.ndarray, angle_deg: float = 30.0) -> tuple[np.ndarray, np.ndarray, float]:
    """Return (sample_points [M,3], sample_weights [M], total_sharp_length) for input dihedral >= angle_deg."""
    if len(F) == 0:
        return np.zeros((0, 3)), np.zeros(0), 0.0
    v0, v1, v2 = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)
    nlen = np.linalg.norm(fn, axis=1, keepdims=True)
    valid = nlen[:, 0] > 1e-14
    fn_u = np.divide(fn, np.maximum(nlen, 1e-30))

    edge_map: dict[tuple[int, int], list[int]] = {}
    for fi in range(len(F)):
        if not valid[fi]:
            continue
        t = F[fi]
        for k in range(3):
            a, b = int(t[k]), int(t[(k + 1) % 3])
            ek = (a, b) if a < b else (b, a)
            edge_map.setdefault(ek, []).append(fi)

    cos_thr = math.cos(math.radians(angle_deg))
    sharp_segs: list[tuple[np.ndarray, np.ndarray, float]] = []
    tot_len = 0.0
    for (a, b), fis in edge_map.items():
        if len(fis) == 2:
            f0, f1 = fis[0], fis[1]
            if float(np.dot(fn_u[f0], fn_u[f1])) <= cos_thr:
                pa, pb = V[a], V[b]
                el = float(np.linalg.norm(pb - pa))
                if el > 1e-12:
                    sharp_segs.append((pa, pb, el))
                    tot_len += el

    if not sharp_segs or tot_len <= 0.0:
        return np.zeros((0, 3)), np.zeros(0), 0.0

    # Sample ~4000 points weighted by segment length
    step = max(tot_len / 4000.0, 1e-9)
    pts: list[np.ndarray] = []
    wts: list[float] = []
    for pa, pb, el in sharp_segs:
        k = max(1, min(64, int(math.ceil(el / step))))
        ts = (np.arange(k, dtype=np.float64) + 0.5) / k
        seg_pts = pa[None, :] + ts[:, None] * (pb - pa)[None, :]
        pts.append(seg_pts)
        wts.extend([el / k] * k)
    return np.vstack(pts), np.asarray(wts, dtype=np.float64), tot_len


def sharp_length_kept_share(
    sharp_pts: np.ndarray,
    sharp_wts: np.ndarray,
    sharp_tot: float,
    poly_obj: Path,
) -> float | None:
    """Share of input sharp-edge length lying within 0.5 * mean_output_edge of an output polygon edge."""
    if sharp_tot <= 0.0 or len(sharp_pts) == 0 or not poly_obj.is_file():
        return None
    Vo, polys = read_poly_obj_edges(poly_obj)
    if len(Vo) == 0 or not polys:
        return 0.0
    edges_set: set[tuple[int, int]] = set()
    for p in polys:
        m = len(p)
        for i in range(m):
            a, b = p[i], p[(i + 1) % m]
            if a != b:
                edges_set.add((a, b) if a < b else (b, a))
    if not edges_set:
        return 0.0
    ea = np.fromiter((e[0] for e in edges_set), dtype=np.int64, count=len(edges_set))
    eb = np.fromiter((e[1] for e in edges_set), dtype=np.int64, count=len(edges_set))
    pa, pb = Vo[ea], Vo[eb]
    lens = np.linalg.norm(pb - pa, axis=1)
    mean_edge = float(lens.mean()) if len(lens) else 0.0
    if mean_edge <= 1e-12:
        return 0.0
    tol = 0.5 * mean_edge
    sub_step = max(tol * 0.25, 1e-9)
    epts: list[np.ndarray] = []
    for i in range(len(ea)):
        el = float(lens[i])
        k = max(2, min(32, int(math.ceil(el / sub_step)) + 1))
        ts = np.linspace(0.0, 1.0, k, dtype=np.float64)
        epts.append(pa[i][None, :] + ts[:, None] * (pb[i] - pa[i])[None, :])
    tree = cKDTree(np.vstack(epts))
    dists, _ = tree.query(sharp_pts, k=1)
    kept = float(sharp_wts[dists <= tol].sum())
    return round(kept / sharp_tot, 6)


def eval_one_run(
    cli: Path,
    perm_ply: Path,
    ref_ply: Path,
    out_dir: Path,
    budget: int,
    sharp_pts: np.ndarray,
    sharp_wts: np.ndarray,
    sharp_tot: float,
    allow_open: bool = False,
) -> dict[str, Any]:
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    q_args = ["quad", str(perm_ply), "--out", str(out_dir), "--budgets", str(budget)]
    if allow_open:
        q_args.append("--allow-open")
    rc, q_out, q_err, q_wall = run_cli(cli, q_args, timeout_s=900)
    hint_fired = HINT_SUBSTR in q_err
    hint_lines = [ln.strip() for ln in q_err.splitlines() if "quad: hint:" in ln]

    poly_obj = out_dir / "lod0_quads_v01.obj"
    tri_glb = out_dir / "lod0_v01.glb"
    rep_path = out_dir / "quad_report.json"

    res: dict[str, Any] = {
        "exit": rc,
        "seconds": round(q_wall, 3),
        "hint_fired": hint_fired,
        "hint_line": hint_lines[0] if hint_lines else None,
        "obj_sha256": sha256_file(poly_obj),
        "glb_sha256": sha256_file(tri_glb),
    }

    if rep_path.is_file():
        qrep = json.loads(rep_path.read_text(encoding="utf-8"))
        lod0 = (qrep.get("report") or {}).get("lods", [{}])[0]
        chk = lod0.get("check") or {}
        res.update(
            {
                "tris": lod0.get("tris"),
                "quads": lod0.get("quads"),
                "tri_faces": lod0.get("tri_faces"),
                "quad_share": lod0.get("quad_share"),
                "flipped_vs_high": lod0.get("flipped_vs_high"),
                "nonmanifold_edges": chk.get("nonmanifold_edges"),
                "inconsistent_edges": chk.get("inconsistent_edges"),
                "boundary_edges": chk.get("boundary_edges"),
                "tri_nonmanifold_edges": chk.get("tri_nonmanifold_edges"),
                "short_edges_merged": lod0.get("short_edges_merged"),
                "coincident_separated": lod0.get("coincident_separated"),
                "nonmanifold_repaired": lod0.get("nonmanifold_repaired"),
            }
        )
    if q_out.strip():
        try:
            qsum = json.loads(q_out.strip().splitlines()[-1])
            wt = qsum.get("watertight_check") or {}
            res["watertight_in"] = wt.get("input_watertight")
            res["watertight_out"] = wt.get("watertight")
            res["opened"] = wt.get("opened")
        except Exception:
            pass

    if tri_glb.is_file():
        g_rc, g_out, _, _ = run_cli(cli, ["diagnose", str(tri_glb)], timeout_s=300)
        if g_rc == 0 and g_out.strip():
            gd = json.loads(g_out)
            res["glb_watertight"] = bool((gd.get("verdict") or {}).get("watertight"))
            res["glb_nm"] = (gd.get("nonmanifold") or {}).get("edges")
            res["glb_bnd"] = (gd.get("boundary") or {}).get("edges")

    if poly_obj.is_file():
        d_rc, d_out, _, _ = run_cli(cli, ["diagnose", str(poly_obj), "--self-intersections"], timeout_s=300)
        if d_rc == 0 and d_out.strip():
            dd = json.loads(d_out)
            si_faces = (dd.get("self_intersections") or {}).get("faces")
            tot_faces = (dd.get("mesh") or {}).get("faces") or 0
            res["si_faces"] = si_faces
            res["diag_faces"] = tot_faces
            res["si_share"] = round(float(si_faces) / max(1, int(tot_faces)), 6) if si_faces is not None else None
            res["diag_watertight"] = bool((dd.get("verdict") or {}).get("watertight"))
            res["diag_nm"] = (dd.get("nonmanifold") or {}).get("edges")
            res["diag_bnd"] = (dd.get("boundary") or {}).get("edges")

        b_rc, b_out, _, _ = run_cli(
            cli,
            ["bench-score", str(ref_ply), str(poly_obj), "--samples", "100000", "--seed", "1", "--json"],
            timeout_s=300,
        )
        if b_rc == 0 and b_out.strip():
            bd = json.loads(b_out)
            m = bd.get("metrics") or {}
            res["mean_vis"] = m.get("mean_vis")
            res["haus_vis"] = m.get("haus_vis")
            res["sil_iou_mean"] = m.get("sil_iou_mean")

        res["sharp_kept"] = sharp_length_kept_share(sharp_pts, sharp_wts, sharp_tot, poly_obj)
    return res


def cmd_table_a(args: argparse.Namespace) -> int:
    prereg = json.loads(PREREG_PATH.read_text(encoding="utf-8"))
    budgets: list[int] = prereg["protocol"]["budgets_triangles"]
    seeds: list[int] = prereg["protocol"]["renumbering_seeds"]
    models: list[dict[str, Any]] = prereg["models"]
    if args.only:
        only_set = set(args.only)
        models = [m for m in models if m["id"] in only_set]

    out_path = Path(args.out)
    data: dict[str, Any] = json.loads(out_path.read_text(encoding="utf-8")) if out_path.is_file() else {"models": {}}
    work_root = Path(args.work)
    work_root.mkdir(parents=True, exist_ok=True)
    saved_meshes_dir = work_root / "saved_s17"
    saved_meshes_dir.mkdir(parents=True, exist_ok=True)

    main_cli = Path(args.main_cli)
    branch_cli = Path(args.branch_cli)

    for idx, m in enumerate(models):
        mid = m["id"]
        if mid in data["models"] and not args.force:
            print(f"[A {idx+1}/{len(models)}] {mid}: cached, skipping", flush=True)
            continue
        check_load()
        t_m0 = time.monotonic()
        src_path = Path(m["path"]).expanduser()
        V, F = load_raw_exact_dedup(src_path)
        m_tmp = work_root / "tmp_model"
        if m_tmp.exists():
            shutil.rmtree(m_tmp)
        m_tmp.mkdir(parents=True, exist_ok=True)

        ref_ply = m_tmp / "ref.ply"
        write_ascii_ply_f64(ref_ply, V, F)
        # Verify input topology + sharp edges
        d_rc, d_out, _, _ = run_cli(branch_cli, ["diagnose", str(ref_ply)], timeout_s=300)
        in_diag = json.loads(d_out) if d_rc == 0 and d_out.strip() else {}
        in_wt = bool((in_diag.get("verdict") or {}).get("watertight"))
        in_ds = (in_diag.get("layers") or {}).get("double_shell_area_share")

        sharp_pts, sharp_wts, sharp_tot = input_sharp_edge_samples(V, F, angle_deg=30.0)
        bbox_diag = float(np.linalg.norm(V.max(0) - V.min(0))) if len(V) else 1.0

        perm_plys: dict[int, Path] = {}
        for s in seeds:
            Vp, Fp = permute_mesh(V, F, s)
            pp = m_tmp / f"perm_{s}.ply"
            write_ascii_ply_f64(pp, Vp, Fp)
            perm_plys[s] = pp

        if mid in VIEW_MODELS:
            shutil.copy2(ref_ply, saved_meshes_dir / f"{mid}__input.ply")

        m_rec: dict[str, Any] = {
            "id": mid,
            "category": m["category"],
            "subtype": m.get("subtype"),
            "input_faces": int(len(F)),
            "input_verts": int(len(V)),
            "input_watertight": in_wt,
            "input_double_shell_share": in_ds,
            "input_sharp_len_rel": round(sharp_tot / max(bbox_diag, 1e-12), 4),
            "cells": {},
        }

        for b in budgets:
            cell_rec: dict[str, Any] = {"budget": b, "main": {}, "branch": {}}
            for s in seeds:
                for arm_name, arm_cli in (("main", main_cli), ("branch", branch_cli)):
                    od = m_tmp / f"out_{b}_{s}_{arm_name}"
                    r = eval_one_run(
                        arm_cli,
                        perm_plys[s],
                        ref_ply,
                        od,
                        b,
                        sharp_pts,
                        sharp_wts,
                        sharp_tot,
                        allow_open=False,
                    )
                    cell_rec[arm_name][str(s)] = r
                    if s == seeds[0] and mid in VIEW_MODELS and (od / "lod0_quads_v01.obj").is_file():
                        shutil.copy2(
                            od / "lod0_quads_v01.obj",
                            saved_meshes_dir / f"{mid}__b{b}__{arm_name}.obj",
                        )
                    shutil.rmtree(od, ignore_errors=True)
            m_rec["cells"][str(b)] = cell_rec
            # Quick progress line
            ms_si = [cell_rec["main"][str(s)].get("si_share") for s in seeds]
            bs_si = [cell_rec["branch"][str(s)].get("si_share") for s in seeds]
            ms_ex = [cell_rec["main"][str(s)].get("exit") for s in seeds]
            bs_ex = [cell_rec["branch"][str(s)].get("exit") for s in seeds]
            print(
                f"  [{mid} @ {b}] exit {ms_ex}->{bs_ex} SI {ms_si}->{bs_si}",
                flush=True,
            )

        shutil.rmtree(m_tmp, ignore_errors=True)
        m_rec["elapsed_s"] = round(time.monotonic() - t_m0, 2)
        data["models"][mid] = m_rec
        save_json(out_path, data)
        print(f"[A {idx+1}/{len(models)}] {mid} done in {m_rec['elapsed_s']}s", flush=True)

    return 0


def med_range(vals: list[float | None]) -> tuple[float | None, float | None, float | None]:
    clean = sorted(float(v) for v in vals if v is not None and math.isfinite(float(v)))
    if not clean:
        return None, None, None
    mid = clean[len(clean) // 2] if len(clean) % 2 == 1 else 0.5 * (clean[len(clean) // 2 - 1] + clean[len(clean) // 2])
    return mid, clean[0], clean[-1]


def cmd_summary_a(args: argparse.Namespace) -> int:
    prereg = json.loads(PREREG_PATH.read_text(encoding="utf-8"))
    budgets: list[int] = prereg["protocol"]["budgets_triangles"]
    seeds: list[str] = [str(s) for s in prereg["protocol"]["renumbering_seeds"]]
    data = json.loads(Path(args.data).read_text(encoding="utf-8"))

    rows: list[dict[str, Any]] = []
    vis_w = vis_t = vis_l = 0
    si_w = si_t = si_l = 0
    cell_w = cell_t = cell_l = 0
    max_ratio = 0.0
    worst_db = -999.0
    wt_violations_branch = 0
    wt_violations_main = 0
    hint_single_wall_fires = 0
    hint_single_wall_total = 0

    for m in prereg["models"]:
        mid = m["id"]
        if mid not in data["models"]:
            continue
        mr = data["models"][mid]
        in_wt = bool(mr["input_watertight"])
        is_single_walled_closed = m["category"] in ("cad_hard_surface", "closed_organic") or mid == "metaballs_02__clean"
        if is_single_walled_closed:
            hint_single_wall_total += 1
            any_hint = any(
                mr["cells"][str(b)]["branch"][s].get("hint_fired")
                for b in budgets
                for s in seeds
            )
            if any_hint:
                hint_single_wall_fires += 1

        for b in budgets:
            cr = mr["cells"][str(b)]
            m_runs = [cr["main"][s] for s in seeds]
            b_runs = [cr["branch"][s] for s in seeds]

            m_ex = "/".join(str(r["exit"]) for r in m_runs)
            b_ex = "/".join(str(r["exit"]) for r in b_runs)
            m_fail = sum(1 for r in m_runs if r["exit"] != 0)
            b_fail = sum(1 for r in b_runs if r["exit"] != 0)

            if in_wt:
                if any(not r.get("glb_watertight", bool(r.get("watertight_out"))) or r["exit"] != 0 for r in m_runs):
                    wt_violations_main += 1
                if any(not r.get("glb_watertight", bool(r.get("watertight_out"))) or r["exit"] != 0 for r in b_runs):
                    wt_violations_branch += 1

            m_si, m_si_lo, m_si_hi = med_range([r.get("si_share") for r in m_runs])
            b_si, b_si_lo, b_si_hi = med_range([r.get("si_share") for r in b_runs])
            m_fl, _, _ = med_range([r.get("flipped_vs_high") for r in m_runs])
            b_fl, _, _ = med_range([r.get("flipped_vs_high") for r in b_runs])
            m_qs, _, _ = med_range([r.get("quad_share") for r in m_runs])
            b_qs, _, _ = med_range([r.get("quad_share") for r in b_runs])
            m_mv, m_mv_lo, m_mv_hi = med_range([r.get("mean_vis") for r in m_runs])
            b_mv, b_mv_lo, b_mv_hi = med_range([r.get("mean_vis") for r in b_runs])
            m_sh, _, _ = med_range([r.get("sharp_kept") for r in m_runs])
            b_sh, _, _ = med_range([r.get("sharp_kept") for r in b_runs])
            m_sec, _, _ = med_range([r.get("seconds") for r in m_runs])
            b_sec, _, _ = med_range([r.get("seconds") for r in b_runs])

            identical_all = all(
                m_runs[i].get("obj_sha256") and m_runs[i].get("obj_sha256") == b_runs[i].get("obj_sha256")
                for i in range(len(seeds))
            )

            if identical_all:
                ratio = 1.0
                loss_db = 0.0
            else:
                dm = max(m_mv or 1e-7, 1e-7)
                db = max(b_mv or 1e-7, 1e-7)
                ratio = db / dm
                loss_db = 20.0 * math.log10(ratio)  # >0 means branch has larger visible error (worse)

            max_ratio = max(max_ratio, ratio)
            worst_db = max(worst_db, loss_db)

            # Visible error W/T/L (0.2 dB tie band)
            if loss_db <= -TIE_DB:
                vis_verdict = "W"
                vis_w += 1
            elif loss_db >= TIE_DB:
                vis_verdict = "L"
                vis_l += 1
            else:
                vis_verdict = "T"
                vis_t += 1

            # Self-intersection W/T/L (0.005 tie band on SI share)
            dsi = (b_si or 0.0) - (m_si or 0.0)
            if dsi <= -0.005:
                si_verdict = "W"
                si_w += 1
            elif dsi >= 0.005:
                si_verdict = "L"
                si_l += 1
            else:
                si_verdict = "T"
                si_t += 1

            # Combined cell verdict: exit-code win/loss first, then visible error (0.2 dB) or SI share (0.005)
            if b_fail < m_fail:
                c_verdict = "W"
                cell_w += 1
            elif b_fail > m_fail:
                c_verdict = "L"
                cell_l += 1
            elif vis_verdict == "L" or si_verdict == "L":
                if vis_verdict == "W" and dsi < 0.01:
                    c_verdict = "W"
                    cell_w += 1
                elif si_verdict == "W" and loss_db < TIE_DB:
                    c_verdict = "W"
                    cell_w += 1
                else:
                    c_verdict = "L"
                    cell_l += 1
            elif vis_verdict == "W" or si_verdict == "W":
                c_verdict = "W"
                cell_w += 1
            else:
                c_verdict = "T"
                cell_t += 1

            wt_str = (
                f"{'Y' if all(r.get('glb_watertight', bool(r.get('watertight_out'))) for r in m_runs) else 'N'}->"
                f"{'Y' if all(r.get('glb_watertight', bool(r.get('watertight_out'))) for r in b_runs) else 'N'}"
                if in_wt
                else "open"
            )
            hint_cnt = sum(1 for r in b_runs if r.get("hint_fired"))

            row = {
                "model": mid,
                "category": m["category"],
                "budget": b,
                "identical_3": identical_all,
                "exit_main": m_ex,
                "exit_branch": b_ex,
                "si_main": m_si,
                "si_main_range": [m_si_lo, m_si_hi],
                "si_branch": b_si,
                "si_branch_range": [b_si_lo, b_si_hi],
                "flip_main": m_fl,
                "flip_branch": b_fl,
                "quad_main": m_qs,
                "quad_branch": b_qs,
                "vis_main": m_mv,
                "vis_branch": b_mv,
                "vis_ratio": round(ratio, 4),
                "vis_loss_db": round(loss_db, 3),
                "sharp_main": m_sh,
                "sharp_branch": b_sh,
                "wt": wt_str,
                "sec_main": m_sec,
                "sec_branch": b_sec,
                "hint_runs": hint_cnt,
                "vis_wtl": vis_verdict,
                "si_wtl": si_verdict,
                "cell_wtl": c_verdict,
            }
            rows.append(row)

    passes_1db = max_ratio <= ONE_DB_FACTOR
    passes_rule = passes_1db and (vis_w >= vis_l) and (si_w >= si_l) and (cell_w >= cell_l) and (wt_violations_branch == 0)

    summary = {
        "cells": len(rows),
        "one_db_factor": round(ONE_DB_FACTOR, 6),
        "max_vis_ratio_branch_over_main": round(max_ratio, 4),
        "worst_vis_loss_db": round(worst_db, 3),
        "passes_1db_bound": passes_1db,
        "vis_wtl_0p2db": {"W": vis_w, "T": vis_t, "L": vis_l},
        "si_wtl_0p005": {"W": si_w, "T": si_t, "L": si_l},
        "combined_cell_wtl": {"W": cell_w, "T": cell_t, "L": cell_l},
        "closed_in_wt_violations": {"main": wt_violations_main, "branch": wt_violations_branch},
        "hint_false_positives_single_wall_closed": {
            "fired_models": hint_single_wall_fires,
            "total_single_wall_closed_models": hint_single_wall_total,
        },
        "verdict": "PASSES" if passes_rule else "FAILS",
        "rows": rows,
    }
    if args.out:
        save_json(Path(args.out), summary)
    print(json.dumps({k: v for k, v in summary.items() if k != "rows"}, indent=2))
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_a = sub.add_parser("table-a")
    p_a.add_argument("--main-cli", required=True)
    p_a.add_argument("--branch-cli", required=True)
    p_a.add_argument("--work", required=True)
    p_a.add_argument("--out", required=True)
    p_a.add_argument("--only", nargs="*")
    p_a.add_argument("--force", action="store_true")
    p_a.set_defaults(func=cmd_table_a)

    p_s = sub.add_parser("summary-a")
    p_s.add_argument("--data", required=True)
    p_s.add_argument("--out")
    p_s.set_defaults(func=cmd_summary_a)

    ns = ap.parse_args()
    sys.exit(ns.func(ns))
