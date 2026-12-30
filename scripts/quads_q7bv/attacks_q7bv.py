#!/usr/bin/env python3
"""FYM-Q7bv attacks B(1)-B(7) and root-cause diagnostics for C (buddha 10000 s42) and D (squirrel 1500, bunny 20000).

Runs one CLI call at a time under `timeout -s KILL <N> prlimit --as=12000000000`, never touches /tmp.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import eval_q7bv as E  # noqa: E402


def make_uv_sphere(radius: float, nlat: int, nlon: int, center: tuple[float, float, float] = (0.0, 0.0, 0.0), invert: bool = False) -> tuple[np.ndarray, np.ndarray]:
    cx, cy, cz = center
    vs = [(cx, cy, cz + radius)]
    for i in range(1, nlat):
        th = math.pi * i / nlat
        for j in range(nlon):
            ph = 2.0 * math.pi * j / nlon
            vs.append(
                (
                    cx + radius * math.sin(th) * math.cos(ph),
                    cy + radius * math.sin(th) * math.sin(ph),
                    cz + radius * math.cos(th),
                )
            )
    vs.append((cx, cy, cz - radius))
    south = len(vs) - 1
    ring = lambda k, j: 1 + k * nlon + (j % nlon)
    fs: list[tuple[int, int, int]] = []
    for j in range(nlon):
        fs.append((0, ring(0, j), ring(0, j + 1)))
    for k in range(nlat - 2):
        for j in range(nlon):
            a, b, c, d = ring(k, j), ring(k, j + 1), ring(k + 1, j + 1), ring(k + 1, j)
            fs.append((a, d, c))
            fs.append((a, c, b))
    kl = nlat - 2
    for j in range(nlon):
        fs.append((south, ring(kl, j + 1), ring(kl, j)))
    V = np.asarray(vs, dtype=np.float64)
    F = np.asarray(fs, dtype=np.int64)
    if invert:
        F = F[:, [0, 2, 1]]
    return V, F


def concat_meshes(meshes: list[tuple[np.ndarray, np.ndarray]]) -> tuple[np.ndarray, np.ndarray]:
    vs, fs = [], []
    off = 0
    for V, F in meshes:
        vs.append(V)
        fs.append(F + off)
        off += len(V)
    return np.vstack(vs), np.vstack(fs)


def make_razor_wedge(half_angle_deg: float = 0.5, nx: int = 32, nz: int = 32) -> tuple[np.ndarray, np.ndarray]:
    """Closed razor wedge: two slanted sheets meeting at z=1 with tiny opening angle 2*half_angle_deg."""
    a = math.radians(half_angle_deg)
    # Closed prism over x in [-1, 1], cross-section triangle (-sin a, 0), (sin a, 0), (0, 1)
    # Subdivide densely so lattice clusters straddle the sharp crest at z=1
    vs: list[tuple[float, float, float]] = []
    fs: list[tuple[int, int, int]] = []
    # Parametric grid u in [0..nx] along x, v in [0..3*nz] around the triangle perimeter
    perim_pts = []
    p0 = np.array([-math.sin(a), 0.0], dtype=np.float64)
    p1 = np.array([math.sin(a), 0.0], dtype=np.float64)
    p2 = np.array([0.0, 1.0], dtype=np.float64)
    corners = [p0, p1, p2]
    nv = 3 * nz
    for j in range(nv):
        seg = j // nz
        t = (j % nz) / nz
        q = (1.0 - t) * corners[seg] + t * corners[(seg + 1) % 3]
        perim_pts.append(q)
    for i in range(nx + 1):
        x = -1.0 + 2.0 * i / nx
        for j in range(nv):
            y, z = perim_pts[j]
            vs.append((x, float(y), float(z)))
    vid = lambda i, j: i * nv + (j % nv)
    for i in range(nx):
        for j in range(nv):
            a0, b0, c0, d0 = vid(i, j), vid(i + 1, j), vid(i + 1, j + 1), vid(i, j + 1)
            fs.append((a0, b0, c0))
            fs.append((a0, c0, d0))
    # End caps at i=0 and i=nx (fan from center of cap)
    for i, rev in ((0, True), (nx, False)):
        x = -1.0 + 2.0 * i / nx
        cen_id = len(vs)
        c2 = (p0 + p1 + p2) / 3.0
        vs.append((x, float(c2[0]), float(c2[1])))
        for j in range(nv):
            u0, u1 = vid(i, j), vid(i, j + 1)
            fs.append((cen_id, u1, u0) if rev else (cen_id, u0, u1))
    V = np.asarray(vs, dtype=np.float64)
    F = np.asarray(fs, dtype=np.int64)
    # Ensure outward positive volume
    vol = float(np.sum(np.einsum("ij,ij->i", V[F[:, 0]], np.cross(V[F[:, 1]], V[F[:, 2]])))) / 6.0
    if vol < 0.0:
        F = F[:, [0, 2, 1]]
    return V, F


def make_single_sheet_u_fold(gap: float = 0.06, thick: float = 0.35, n: int = 28) -> tuple[np.ndarray, np.ndarray]:
    """Closed single-sheet U-channel block: thick walls (0.35), narrow interior slot of width `gap` (fold-back of a single sheet)."""
    # 2D U-polygon in (y, z), extruded along x in [-0.8, 0.8]
    # Outer: y in [-(gap/2 + thick), +(gap/2 + thick)], z in [0, 1.0]
    # Slot cut from top: y in [-gap/2, +gap/2], z in [0.25, 1.0]
    g2 = 0.5 * gap
    w = g2 + thick
    poly2d = [
        (-w, 0.0),
        (w, 0.0),
        (w, 1.0),
        (g2, 1.0),
        (g2, 0.25),
        (-g2, 0.25),
        (-g2, 1.0),
        (-w, 1.0),
    ]
    # Subdivide each 2D segment into n steps
    ring2d: list[tuple[float, float]] = []
    for k in range(len(poly2d)):
        a = np.asarray(poly2d[k], dtype=np.float64)
        b = np.asarray(poly2d[(k + 1) % len(poly2d)], dtype=np.float64)
        steps = max(4, int(round(n * float(np.linalg.norm(b - a)))))
        for s in range(steps):
            t = s / steps
            q = (1.0 - t) * a + t * b
            ring2d.append((float(q[0]), float(q[1])))
    m = len(ring2d)
    nx = n
    vs: list[tuple[float, float, float]] = []
    fs: list[tuple[int, int, int]] = []
    for i in range(nx + 1):
        x = -0.8 + 1.6 * i / nx
        for y, z in ring2d:
            vs.append((x, y, z))
    vid = lambda i, j: i * m + (j % m)
    for i in range(nx):
        for j in range(m):
            a0, b0, c0, d0 = vid(i, j), vid(i + 1, j), vid(i + 1, j + 1), vid(i, j + 1)
            fs.append((a0, b0, c0))
            fs.append((a0, c0, d0))
    # Decompose U end-caps into 3 rectangles: bottom [-w..w]x[0..0.25], left [-w..-g2]x[0.25..1], right [g2..w]x[0.25..1]
    # Simpler: leave open sheet (`close: off`) or triangulate polygon via scipy/earclip. Wait: open U-ribbon (no end caps)
    # IS literally an open single-sheet surface with a 180-deg fold-back within 2 spacings!
    # Let's make BOTH: an open single-sheet U-ribbon (for open single-sheet fold-back) AND check fandisk @ 1500!
    V = np.asarray(vs, dtype=np.float64)
    F = np.asarray(fs, dtype=np.int64)
    return V, F


def run_pair(
    main_cli: Path,
    branch_cli: Path,
    mesh_ply: Path,
    work_dir: Path,
    budget: int,
    allow_open: bool = False,
    params_json: str | None = None,
    debug_stages: bool = False,
) -> dict[str, Any]:
    work_dir.mkdir(parents=True, exist_ok=True)
    sharp_pts = np.zeros((0, 3))
    sharp_wts = np.zeros(0)
    out: dict[str, Any] = {}
    for arm, cli in (("main", main_cli), ("branch", branch_cli)):
        od = work_dir / f"out_{arm}"
        if od.exists():
            shutil.rmtree(od)
        od.mkdir(parents=True, exist_ok=True)
        q_args = ["quad", str(mesh_ply), "--out", str(od), "--budgets", str(budget)]
        if allow_open:
            q_args.append("--allow-open")
        if params_json:
            q_args.extend(["--params", params_json])
        env_ex = {}
        if debug_stages:
            st_dir = od / "stages"
            st_dir.mkdir(parents=True, exist_ok=True)
            env_ex["FYM_DEBUG_STAGES"] = str(st_dir)
        rc, q_out, q_err, wall = E.run_cli(cli, q_args, timeout_s=900, env_extra=env_ex)
        poly_obj = od / "lod0_quads_v01.obj"
        rep_p = od / "quad_report.json"
        rec: dict[str, Any] = {
            "exit": rc,
            "seconds": round(wall, 3),
            "stderr_tail": q_err.strip()[-400:],
            "hint_fired": E.HINT_SUBSTR in q_err,
            "obj_sha256": E.sha256_file(poly_obj),
            "glb_sha256": E.sha256_file(od / "lod0_v01.glb"),
        }
        if rep_p.is_file():
            qr = json.loads(rep_p.read_text(encoding="utf-8"))
            rep = qr.get("report") or {}
            lod0 = (rep.get("lods") or [{}])[0]
            rec["quad_share"] = lod0.get("quad_share")
            rec["flipped_vs_high"] = lod0.get("flipped_vs_high")
            rec["tris"] = lod0.get("tris")
            rec["check"] = lod0.get("check")
            rec["reduce"] = lod0.get("reduce")
            rec["defects_in_reduce_refit"] = lod0.get("defects_in_reduce_refit")
            rec["short_edges_merged"] = lod0.get("short_edges_merged")
            rec["coincident_separated"] = lod0.get("coincident_separated")
            rec["nonmanifold_repaired"] = lod0.get("nonmanifold_repaired")
            rec["untangle_high"] = lod0.get("untangle_high")
            rec["scale_search"] = rep.get("scale_search")
            rec["extraction_scale"] = (rep.get("extraction") or {}).get("scale")
        if poly_obj.is_file():
            d_rc, d_out, _, _ = E.run_cli(cli, ["diagnose", str(poly_obj), "--self-intersections"], timeout_s=300)
            if d_rc == 0 and d_out.strip():
                dd = json.loads(d_out)
                sif = (dd.get("self_intersections") or {}).get("faces")
                nf = (dd.get("mesh") or {}).get("faces") or 1
                rec["si_faces"] = sif
                rec["si_share"] = round(float(sif) / max(1, int(nf)), 6) if sif is not None else None
                rec["diag_nm"] = (dd.get("nonmanifold") or {}).get("edges")
                rec["diag_bnd"] = (dd.get("boundary") or {}).get("edges")
                rec["diag_wt"] = (dd.get("verdict") or {}).get("watertight")
            b_rc, b_out, _, _ = E.run_cli(
                cli,
                ["bench-score", str(mesh_ply), str(poly_obj), "--samples", "100000", "--seed", "1", "--json"],
                timeout_s=300,
            )
            if b_rc == 0 and b_out.strip():
                bd = json.loads(b_out)
                rec["mean_vis"] = (bd.get("metrics") or {}).get("mean_vis")
        if debug_stages:
            st_info = {}
            st_dir = od / "stages"
            if st_dir.is_dir():
                for sp in sorted(st_dir.glob("*")):
                    if sp.suffix.lower() in (".obj", ".glb", ".ply"):
                        d_rc, d_out, _, _ = E.run_cli(cli, ["diagnose", str(sp), "--self-intersections"], timeout_s=180)
                        if d_rc == 0 and d_out.strip():
                            dd = json.loads(d_out)
                            st_info[sp.name] = {
                                "faces": (dd.get("mesh") or {}).get("faces"),
                                "nm": (dd.get("nonmanifold") or {}).get("edges"),
                                "bnd": (dd.get("boundary") or {}).get("edges"),
                                "deg": (dd.get("degenerate") or {}).get("zero_area_faces"),
                                "si_faces": (dd.get("self_intersections") or {}).get("faces"),
                                "sha256": E.sha256_file(sp),
                            }
            rec["stages"] = st_info
        out[arm] = rec
    out["byte_identical_obj"] = (
        out["main"].get("obj_sha256") is not None
        and out["main"].get("obj_sha256") == out["branch"].get("obj_sha256")
    )
    return out


def run_all(args: argparse.Namespace) -> int:
    main_cli = Path(args.main_cli)
    branch_cli = Path(args.branch_cli)
    work = Path(args.work)
    work.mkdir(parents=True, exist_ok=True)
    out_path = Path(args.out)
    results: dict[str, Any] = json.loads(out_path.read_text(encoding="utf-8")) if out_path.is_file() else {}

    E.check_load()

    # ---- B(1): Inconsistent winding / inside-out components ----
    if "B1_winding" not in results:
        print("[B1] Inconsistent winding & inside-out components...", flush=True)
        b1_dir = work / "b1"
        b1_dir.mkdir(parents=True, exist_ok=True)
        # 1a: single inside-out hollow double sphere
        Vo, Fo = make_uv_sphere(1.0, 28, 56, invert=True)
        Vi, Fi = make_uv_sphere(0.96, 28, 56, invert=False)  # both inverted relative to hollow shell!
        V1a, F1a = concat_meshes([(Vo, Fo), (Vi, Fi)])
        p1a = b1_dir / "inside_out_hollow.ply"
        E.write_ascii_ply_f64(p1a, V1a, F1a)

        # 1b: two adjacent spheres separated by gap 0.03 (within 2 quad spacings ~ 0.35), one outward, one inside-out!
        Va, Fa = make_uv_sphere(1.0, 28, 56, center=(0.0, 0.0, 0.0), invert=False)
        Vb, Fb = make_uv_sphere(1.0, 28, 56, center=(2.03, 0.0, 0.0), invert=True)
        V1b, F1b = concat_meshes([(Va, Fa), (Vb, Fb)])
        p1b = b1_dir / "mixed_adjacent_spheres.ply"
        E.write_ascii_ply_f64(p1b, V1b, F1b)

        # 1c: checkerboard inconsistent winding (every 2nd triangle flipped)
        Vc, Fc = make_uv_sphere(1.0, 28, 56, invert=False)
        Fc_chk = Fc.copy()
        Fc_chk[1::2] = Fc_chk[1::2][:, [0, 2, 1]]
        p1c = b1_dir / "checkerboard_sphere.ply"
        E.write_ascii_ply_f64(p1c, Vc, Fc_chk)

        results["B1_winding"] = {
            "inside_out_hollow": run_pair(main_cli, branch_cli, p1a, b1_dir / "r1a", 1200, allow_open=True),
            "mixed_adjacent_spheres": run_pair(main_cli, branch_cli, p1b, b1_dir / "r1b", 1200, allow_open=True),
            "checkerboard_sphere": run_pair(main_cli, branch_cli, p1c, b1_dir / "r1c", 800, allow_open=True),
        }
        E.save_json(out_path, results)

    # ---- B(2): Cluster straddling a sharp edge (summed normal near zero) ----
    if "B2_sharp_cancel" not in results:
        print("[B2] Cluster straddling razor-sharp edge (near-zero summed normal)...", flush=True)
        b2_dir = work / "b2"
        b2_dir.mkdir(parents=True, exist_ok=True)
        Vw1, Fw1 = make_razor_wedge(half_angle_deg=0.5, nx=32, nz=32)
        pw1 = b2_dir / "razor_1deg.ply"
        E.write_ascii_ply_f64(pw1, Vw1, Fw1)
        Vw2, Fw2 = make_razor_wedge(half_angle_deg=0.01, nx=32, nz=32)
        pw2 = b2_dir / "razor_0p02deg.ply"
        E.write_ascii_ply_f64(pw2, Vw2, Fw2)
        results["B2_sharp_cancel"] = {
            "razor_1deg": run_pair(main_cli, branch_cli, pw1, b2_dir / "r1", 600, allow_open=True),
            "razor_0p02deg": run_pair(main_cli, branch_cli, pw2, b2_dir / "r2", 600, allow_open=True),
        }
        E.save_json(out_path, results)

    # ---- B(3): No agreeing face within 2 spacings ----
    if "B3_no_agreeing_within_2s" not in results:
        print("[B3] No agreeing face within 2 spacings...", flush=True)
        b3_dir = work / "b3"
        b3_dir.mkdir(parents=True, exist_ok=True)
        # Open disk facing -Z right next to a small patch facing +Z far outside 2 spacings (close=off via params)
        # Better: a closed very thin needle/pancake where at budget 120 the spacing > half-extent so opposite sheet is closer and agreeing sheet at rim is within/beyond 2s, plus an open two-sheet offset fixture with close=off!
        # Let's build an open two-sheet fixture where top sheet has a hole of radius 0.6 (> 2 spacings at budget 1200) directly above bottom sheet at z=-0.02!
        vs, fs = [], []
        n = 40
        # Bottom sheet z = -0.02, normal -Z, covering [-1,1]^2
        for j in range(n + 1):
            for i in range(n + 1):
                vs.append((-1.0 + 2.0 * i / n, -1.0 + 2.0 * j / n, -0.02))
        bid = lambda i, j: j * (n + 1) + i
        for j in range(n):
            for i in range(n):
                a0, b0, c0, d0 = bid(i, j), bid(i + 1, j), bid(i + 1, j + 1), bid(i, j + 1)
                fs.append((a0, c0, b0))
                fs.append((a0, d0, c0))
        # Top sheet z = 0.0, normal +Z, with central hole r < 0.55 (at budget 1200 spacing ~ 0.11 -> 2*spacing ~ 0.22 < 0.55!)
        off = len(vs)
        for j in range(n + 1):
            for i in range(n + 1):
                vs.append((-1.0 + 2.0 * i / n, -1.0 + 2.0 * j / n, 0.0))
        tid = lambda i, j: off + j * (n + 1) + i
        for j in range(n):
            for i in range(n):
                cx = -1.0 + 2.0 * (i + 0.5) / n
                cy = -1.0 + 2.0 * (j + 0.5) / n
                if math.hypot(cx, cy) < 0.55:
                    continue
                a0, b0, c0, d0 = tid(i, j), tid(i + 1, j), tid(i + 1, j + 1), tid(i, j + 1)
                fs.append((a0, b0, c0))
                fs.append((a0, c0, d0))
        p3 = b3_dir / "two_sheets_wide_hole.ply"
        E.write_ascii_ply_f64(p3, np.asarray(vs, dtype=np.float64), np.asarray(fs, dtype=np.int64))
        results["B3_no_agreeing_within_2s"] = {
            "shelled_default": run_pair(main_cli, branch_cli, p3, b3_dir / "r_default", 1200, allow_open=True),
            "work_as_is_no_close": run_pair(
                main_cli,
                branch_cli,
                p3,
                b3_dir / "r_asis",
                1200,
                allow_open=True,
                params_json='{"work_mode":"as_is","close":{"mode":"off"}}',
            ),
        }
        E.save_json(out_path, results)

    # ---- B(4): Single-sheet surfaces with a fold-back within 2 spacings + fandisk 750 (1500 tris) ----
    if "B4_single_sheet_foldback" not in results:
        print("[B4] Single-sheet fold-back within 2 spacings & fandisk 1500...", flush=True)
        b4_dir = work / "b4"
        b4_dir.mkdir(parents=True, exist_ok=True)
        fandisk_src = Path(os.path.expanduser("~/.cache/fymesher-bench/raw/fandisk/fandisk.obj"))
        Vf, Ff = E.load_raw_exact_dedup(fandisk_src)
        pf = b4_dir / "fandisk_ref.ply"
        E.write_ascii_ply_f64(pf, Vf, Ff)
        s_pts, s_wts, s_tot = E.input_sharp_edge_samples(Vf, Ff, 30.0)
        fd_res = run_pair(main_cli, branch_cli, pf, b4_dir / "fandisk_1500", 1500, debug_stages=True)
        for arm in ("main", "branch"):
            p_obj = b4_dir / "fandisk_1500" / f"out_{arm}" / "lod0_quads_v01.obj"
            fd_res[arm]["sharp_kept"] = E.sharp_length_kept_share(s_pts, s_wts, s_tot, p_obj)

        Vu, Fu = make_single_sheet_u_fold(gap=0.05, thick=0.35, n=28)
        pu = b4_dir / "u_fold_open_single_sheet.ply"
        E.write_ascii_ply_f64(pu, Vu, Fu)
        uf_res = run_pair(
            main_cli,
            branch_cli,
            pu,
            b4_dir / "u_fold_asis",
            800,
            allow_open=True,
            params_json='{"work_mode":"as_is","close":{"mode":"off"}}',
        )
        results["B4_single_sheet_foldback"] = {
            "fandisk_1500": fd_res,
            "u_fold_open_single_sheet": uf_res,
        }
        E.save_json(out_path, results)

    # ---- B(6): merge_keeps_topology on open input with --allow-open ----
    if "B6_open_boundary_edges" not in results:
        print("[B6] Open inputs with --allow-open (boundary edges must not grow)...", flush=True)
        b6_dir = work / "b6"
        b6_dir.mkdir(parents=True, exist_ok=True)
        bunny_src = Path(os.path.expanduser("~/.cache/fymesher-bench/converted/stanford-bunny.obj"))
        Vb, Fb = E.load_raw_exact_dedup(bunny_src)
        pb = b6_dir / "bunny_open.ply"
        E.write_ascii_ply_f64(pb, Vb, Fb)
        results["B6_open_boundary_edges"] = {
            "bunny_1500_close_off": run_pair(
                main_cli,
                branch_cli,
                pb,
                b6_dir / "bunny_close_off",
                1500,
                allow_open=True,
                params_json='{"close":{"mode":"off"}}',
            ),
            "bunny_1500_default": run_pair(main_cli, branch_cli, pb, b6_dir / "bunny_default", 1500, allow_open=True),
        }
        E.save_json(out_path, results)

    # ---- B(7): Determinism: 3 runs x 1 / 4 / 16 threads ----
    if "B7_determinism" not in results:
        print("[B7] Determinism across 3 runs x 1 / 4 / 16 threads...", flush=True)
        b7_dir = work / "b7"
        b7_dir.mkdir(parents=True, exist_ok=True)
        tshirt_src = Path(os.path.expanduser("~/.cache/fymesher-bench/raw/arena-sf3d-tshirt/a_black_t-shirt_with_the_peace_sign_on_it.glb"))
        Vt, Ft = E.load_raw_exact_dedup(tshirt_src)
        pt = b7_dir / "tshirt.ply"
        E.write_ascii_ply_f64(pt, Vt, Ft)
        hashes: list[dict[str, Any]] = []
        for th in (1, 4, 16):
            for r_idx in range(3):
                od = b7_dir / f"t{th}_r{r_idx}"
                if od.exists():
                    shutil.rmtree(od)
                od.mkdir(parents=True, exist_ok=True)
                rc, _, _, wall = E.run_cli(
                    branch_cli,
                    ["quad", str(pt), "--out", str(od), "--budgets", "2500"],
                    timeout_s=600,
                    env_extra={"RAYON_NUM_THREADS": str(th)},
                )
                hashes.append(
                    {
                        "threads": th,
                        "run": r_idx,
                        "exit": rc,
                        "seconds": round(wall, 3),
                        "obj_sha256": E.sha256_file(od / "lod0_quads_v01.obj"),
                        "glb_sha256": E.sha256_file(od / "lod0_v01.glb"),
                    }
                )
                shutil.rmtree(od, ignore_errors=True)
        uniq_obj = sorted(set(h["obj_sha256"] for h in hashes if h["obj_sha256"]))
        uniq_glb = sorted(set(h["glb_sha256"] for h in hashes if h["glb_sha256"]))
        results["B7_determinism"] = {
            "runs": hashes,
            "all_obj_identical": len(uniq_obj) == 1 and all(h["exit"] == 0 for h in hashes),
            "all_glb_identical": len(uniq_glb) == 1 and all(h["exit"] == 0 for h in hashes),
        }
        E.save_json(out_path, results)

    # ---- D: The two worse cells (squirrel 1500, bunny 20000) ----
    if "D_worse_cells" not in results:
        print("[D] Diagnosing squirrel 1500 and bunny 20000 (seed 17, stage dumps)...", flush=True)
        d_dir = work / "d_cells"
        d_dir.mkdir(parents=True, exist_ok=True)
        sq_src = Path(os.path.expanduser("~/.cache/fymesher-bench/raw/gso-squirrel/model.obj"))
        Vs, Fs = E.load_raw_exact_dedup(sq_src)
        Vs17, Fs17 = E.permute_mesh(Vs, Fs, 17)
        psq = d_dir / "squirrel_s17.ply"
        E.write_ascii_ply_f64(psq, Vs17, Fs17)
        sq_res = run_pair(main_cli, branch_cli, psq, d_dir / "squirrel_1500", 1500, debug_stages=True)

        bn_src = Path(os.path.expanduser("~/.cache/fymesher-bench/converted/stanford-bunny.obj"))
        Vbn, Fbn = E.load_raw_exact_dedup(bn_src)
        Vbn17, Fbn17 = E.permute_mesh(Vbn, Fbn, 17)
        pbn = d_dir / "bunny_s17.ply"
        E.write_ascii_ply_f64(pbn, Vbn17, Fbn17)
        bn_res = run_pair(main_cli, branch_cli, pbn, d_dir / "bunny_20000", 20000, debug_stages=True)

        results["D_worse_cells"] = {
            "squirrel_1500_s17": sq_res,
            "bunny_20000_s17": bn_res,
        }
        E.save_json(out_path, results)

    # ---- C: The leftover (buddha 10000 renumbering 42) ----
    if "C_buddha_10000_s42" not in results:
        print("[C] Reproducing buddha 10000 renumbering 42 with stage dumps...", flush=True)
        c_dir = work / "c_buddha"
        c_dir.mkdir(parents=True, exist_ok=True)
        # Q7 item 6: stanford happy buddha cleaned with `clean --params '{"close":"outer"}'`
        bud_raw = Path(os.path.expanduser("~/.cache/fymesher-bench/raw/stanford-happy-buddha/happy_vrip.ply"))
        if not bud_raw.is_file():
            bud_raw = Path(os.path.expanduser("~/.cache/fymesher-bench/converted/stanford-happy-buddha.obj"))
        bud_clean = c_dir / "buddha_clean.glb"
        rc_c, _, err_c, wall_c = E.run_cli(
            branch_cli,
            ["clean", str(bud_raw), "-o", str(bud_clean), "--params", '{"close":"outer"}'],
            timeout_s=900,
        )
        print(f"  buddha clean rc={rc_c} ({wall_c:.1f}s)", flush=True)
        if rc_c == 0 and bud_clean.is_file():
            Vbu, Fbu = E.load_raw_exact_dedup(bud_clean)
            Vbu42, Fbu42 = E.permute_mesh(Vbu, Fbu, 42)
            pbu42 = c_dir / "buddha_clean_s42.ply"
            E.write_ascii_ply_f64(pbu42, Vbu42, Fbu42)
            # Run branch ONLY first with stage dumps + FYM_DEBUG_RING=1 (main takes 777s on buddha 10000!)
            od = c_dir / "out_branch_s42"
            if od.exists():
                shutil.rmtree(od)
            od.mkdir(parents=True, exist_ok=True)
            st_dir = od / "stages"
            st_dir.mkdir(parents=True, exist_ok=True)
            rc_q, q_out, q_err, wall_q = E.run_cli(
                branch_cli,
                ["quad", str(pbu42), "--out", str(od), "--budgets", "10000"],
                timeout_s=900,
                env_extra={"FYM_DEBUG_STAGES": str(st_dir)},
            )
            c_rec: dict[str, Any] = {
                "clean_rc": rc_c,
                "clean_faces": int(len(Fbu)),
                "quad_exit": rc_q,
                "quad_seconds": round(wall_q, 3),
                "stderr_tail": q_err.strip()[-500:],
                "stages": {},
            }
            rep_p = od / "quad_report.json"
            if rep_p.is_file():
                qr = json.loads(rep_p.read_text(encoding="utf-8"))
                lod0 = ((qr.get("report") or {}).get("lods") or [{}])[0]
                c_rec["lod0_check"] = lod0.get("check")
                c_rec["lod0_reduce"] = lod0.get("reduce")
                c_rec["defects_in_reduce_refit"] = lod0.get("defects_in_reduce_refit")
                c_rec["nonmanifold_repaired"] = lod0.get("nonmanifold_repaired")
                c_rec["short_edges_merged"] = lod0.get("short_edges_merged")
            for sp in sorted(st_dir.glob("*")):
                if sp.suffix.lower() in (".obj", ".glb", ".ply"):
                    d_rc, d_out, _, _ = E.run_cli(branch_cli, ["diagnose", str(sp)], timeout_s=180)
                    if d_rc == 0 and d_out.strip():
                        dd = json.loads(d_out)
                        c_rec["stages"][sp.name] = {
                            "faces": (dd.get("mesh") or {}).get("faces"),
                            "nm": (dd.get("nonmanifold") or {}).get("edges"),
                            "bnd": (dd.get("boundary") or {}).get("edges"),
                            "deg": (dd.get("degenerate") or {}).get("zero_area_faces"),
                            "dup_same": (dd.get("duplicates") or {}).get("same_winding_faces"),
                            "dup_opp": (dd.get("duplicates") or {}).get("opposite_winding_pairs"),
                        }
            results["C_buddha_10000_s42"] = c_rec
            E.save_json(out_path, results)

    print("[attacks_q7bv] Done.", flush=True)
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--main-cli", required=True)
    ap.add_argument("--branch-cli", required=True)
    ap.add_argument("--work", required=True)
    ap.add_argument("--out", required=True)
    sys.exit(run_all(ap.parse_args()))
