#!/usr/bin/env python3
"""Post-fix FYM-Q7bv validation checks on fymesher-final vs fymesher-q7b vs fymesher-main:
- B(1) post-fix winding check (checkerboard_sphere fallback, inside_out_hollow, mixed_adjacent_spheres, single_inverted_sphere)
- B(2) post-fix near-zero summed normal check (razor_1deg, razor_0p02deg)
- B(5) separate_face_sharing stage-dump & synthetic 160*tol flip/SI analysis
- C: buddha 10000 across all 3 numpy default_rng renumberings (17, 42, 7) on q7b vs final
- Switch check: --params '{"extract":{"oriented_projection":false}}' on the >1 dB cells

Sequential execution; every fymesher call runs under `timeout -s KILL <N> prlimit --as=12000000000`.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import sys
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import attacks_q7bv as A  # noqa: E402
import eval_q7bv as E  # noqa: E402


def permute_np_rng(V: np.ndarray, F: np.ndarray, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Q7b's numpy default_rng vertex permutation."""
    perm = np.random.default_rng(seed).permutation(len(V))
    inv = np.empty_like(perm)
    inv[perm] = np.arange(len(V))
    return V[perm], inv[F]


def run_single(
    cli: Path,
    mesh_ply: Path,
    ref_ply: Path,
    out_dir: Path,
    budget: int,
    allow_open: bool = False,
    params_json: str | None = None,
    debug_stages: bool = False,
) -> dict[str, Any]:
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    q_args = ["quad", str(mesh_ply), "--out", str(out_dir), "--budgets", str(budget)]
    if allow_open:
        q_args.append("--allow-open")
    if params_json:
        q_args.extend(["--params", params_json])
    env_ex = {}
    if debug_stages:
        st_dir = out_dir / "stages"
        st_dir.mkdir(parents=True, exist_ok=True)
        env_ex["FYM_DEBUG_STAGES"] = str(st_dir)
    rc, _, q_err, wall = E.run_cli(cli, q_args, timeout_s=900, env_extra=env_ex)
    poly_obj = out_dir / "lod0_quads_v01.obj"
    glb_p = out_dir / "lod0_v01.glb"
    rep_p = out_dir / "quad_report.json"
    rec: dict[str, Any] = {
        "exit": rc,
        "seconds": round(wall, 3),
        "hint_fired": E.HINT_SUBSTR in q_err,
        "stderr_tail": q_err.strip()[-300:],
        "obj_sha256": E.sha256_file(poly_obj),
        "glb_sha256": E.sha256_file(glb_p),
    }
    if rep_p.is_file():
        qr = json.loads(rep_p.read_text(encoding="utf-8"))
        rep = qr.get("report") or {}
        lod0 = (rep.get("lods") or [{}])[0]
        rec["quad_share"] = lod0.get("quad_share")
        rec["flipped_vs_high"] = lod0.get("flipped_vs_high")
        rec["tris"] = lod0.get("tris")
        rec["check"] = lod0.get("check")
        rec["short_edges_merged"] = lod0.get("short_edges_merged")
        rec["coincident_separated"] = lod0.get("coincident_separated")
        rec["nonmanifold_repaired"] = lod0.get("nonmanifold_repaired")
    if poly_obj.is_file():
        d_rc, d_out, _, _ = E.run_cli(cli, ["diagnose", str(poly_obj), "--self-intersections"], timeout_s=300)
        if d_rc == 0 and d_out.strip():
            dd = json.loads(d_out)
            sif = (dd.get("self_intersections") or {}).get("faces")
            nf = (dd.get("mesh") or {}).get("faces") or 1
            rec["si_faces"] = sif
            rec["si_share"] = round(float(sif) / max(1, int(nf)), 6) if sif is not None else None
        b_rc, b_out, _, _ = E.run_cli(
            cli,
            ["bench-score", str(ref_ply), str(poly_obj), "--samples", "100000", "--seed", "1", "--json"],
            timeout_s=300,
        )
        if b_rc == 0 and b_out.strip():
            bd = json.loads(b_out)
            rec["mean_vis"] = (bd.get("metrics") or {}).get("mean_vis")
    if glb_p.is_file():
        g_rc, g_out, _, _ = E.run_cli(cli, ["diagnose", str(glb_p)], timeout_s=180)
        if g_rc == 0 and g_out.strip():
            gd = json.loads(g_out)
            rec["glb_wt"] = (gd.get("verdict") or {}).get("watertight")
            rec["glb_nm"] = (gd.get("nonmanifold") or {}).get("edges")
            rec["glb_bnd"] = (gd.get("boundary") or {}).get("edges")
    if debug_stages:
        st_info = {}
        st_dir = out_dir / "stages"
        if st_dir.is_dir():
            for sp in sorted(st_dir.glob("*")):
                if sp.suffix.lower() in (".obj", ".glb", ".ply"):
                    d_rc, d_out, _, _ = E.run_cli(cli, ["diagnose", str(sp), "--self-intersections"], timeout_s=180)
                    if d_rc == 0 and d_out.strip():
                        dd = json.loads(d_out)
                        nf = (dd.get("mesh") or {}).get("faces") or 1
                        sif = (dd.get("self_intersections") or {}).get("faces")
                        st_info[sp.name] = {
                            "faces": nf,
                            "nm": (dd.get("nonmanifold") or {}).get("edges"),
                            "bnd": (dd.get("boundary") or {}).get("edges"),
                            "si_faces": sif,
                            "si_share": round(float(sif) / max(1, int(nf)), 6) if sif is not None else None,
                        }
        rec["stages"] = st_info
    return rec


def b5_synthetic_separate_face_sharing_sim(tol: float = 1e-5) -> dict[str, Any]:
    """Exact Python replica of cleanup::separate_face_sharing on a 3-vertex knot + narrow adjacent triangle (< 160*tol)."""
    # Positions:
    # v0 = (0, 0, 0), v6 = (1e-6, 0, 0) [coincident pair < tol=1e-5 sharing face (0, 1, 6)]
    # Ring neighbours of v6 placed at x = 10*tol, 20*tol, 40*tol, 80*tol along +X so centroid direction is +X
    # and steps 10, 20, 40, 80 * tol each land within < tol of v1..v4, forcing step m = 160.0 * tol!
    # Adjacent narrow triangle (6, 7, 8) has opposite edge x = 50 * tol (between 0 and 160*tol),
    # and neighbouring triangle (7, 9, 8) covers x in [50*tol, 300*tol].
    pos = np.array(
        [
            [0.0, 0.0, 0.0],              # 0: coincident partner a=0
            [10.0 * tol, 0.2 * tol, 0.0], # 1: blocks m=10
            [20.0 * tol, -0.2 * tol, 0.0],# 2: blocks m=20
            [40.0 * tol, 0.2 * tol, 0.0], # 3: blocks m=40
            [80.0 * tol, -0.2 * tol, 0.0],# 4: blocks m=80
            [400.0 * tol, 0.0, 0.0],      # 5: far centroid anchor so mean neighbour direction is +X
            [0.1 * tol, 0.0, 0.0],        # 6: vertex b=6 (dist(0,6) = 0.1*tol < tol)
            [50.0 * tol, -0.02, 0.0],     # 7: narrow tri corner u
            [50.0 * tol, 0.02, 0.0],      # 8: narrow tri corner v
            [250.0 * tol, 0.0, 0.0],      # 9: adjacent tri apex on +X side of (7,8)
        ],
        dtype=np.float64,
    )
    faces = [
        [0, 1, 6],
        [6, 1, 2],
        [6, 2, 3],
        [6, 3, 4],
        [6, 4, 5],
        [6, 7, 8],  # narrow valid +Z triangle before nudge: x_6 = 0.1*tol < 50*tol
        [7, 9, 8],  # adjacent valid +Z triangle on [50*tol, 250*tol]
    ]

    def tri_normal_z(p: np.ndarray, f: list[int]) -> float:
        a, b, c = p[f[0]], p[f[1]], p[f[2]]
        n = np.cross(b - a, c - a)
        return float(n[2])

    nz_before = tri_normal_z(pos, faces[5])
    # Exact replica of cleanup::separate_face_sharing (cleanup.rs:668-730)
    pos_after = pos.copy()
    moved = 0
    chosen_m = None
    for _ in range(4):
        pairs = []
        for f in faces:
            for i in range(len(f)):
                for j in range(i + 1, len(f)):
                    a, b = min(f[i], f[j]), max(f[i], f[j])
                    if a != b and float(np.linalg.norm(pos_after[a] - pos_after[b])) < tol:
                        pairs.append((a, b))
        pairs = sorted(set(pairs))
        if not pairs:
            break
        for a, b in pairs:
            pa, pb = pos_after[a], pos_after[b]
            if float(np.linalg.norm(pa - pb)) >= tol:
                continue
            c = np.zeros(3, dtype=np.float64)
            k = 0.0
            for f in faces:
                if b in f:
                    idx = f.index(b)
                    for w in (f[(idx + 1) % len(f)], f[(idx - 1) % len(f)]):
                        if float(np.linalg.norm(pos_after[w] - pb)) >= tol:
                            c += pos_after[w]
                            k += 1.0
            d = (c / k - pb) if k > 0 else np.zeros(3)
            dn = float(np.linalg.norm(d))
            d = d / dn if dn > 0 else np.array([1.0, 0.0, 0.0])
            ring = [w for f in faces if b in f for w in f if w != b]
            q = pb.copy()
            for m in (10.0, 20.0, 40.0, 80.0, 160.0):
                q = pb + d * (m * tol)
                if all(float(np.linalg.norm(pos_after[w] - q)) >= tol for w in ring):
                    chosen_m = m
                    break
            pos_after[b] = q
            moved += 1

    nz_after = tri_normal_z(pos_after, faces[5])
    # Check coplanar overlap / self-intersection between flipped faces[5] (6,7,8) and faces[6] (7,9,8):
    # Before: x_6 = 0.1*tol < 50*tol, x_9 = 250*tol > 50*tol -> disjoint interiors across edge (7,8).
    # After: x_6 > 159*tol > 50*tol and x_9 = 250*tol > 50*tol -> (6,7,8) folds right over (7,9,8)!
    overlaps_neighbor = bool(pos_after[6, 0] > pos_after[7, 0] and pos_after[9, 0] > pos_after[7, 0])
    return {
        "tol": tol,
        "moved": moved,
        "chosen_step_x_tol": chosen_m,
        "b_x_before": float(pos[6, 0]),
        "b_x_after": float(pos_after[6, 0]),
        "opposite_edge_x": float(pos[7, 0]),
        "narrow_tri_normal_z_before": nz_before,
        "narrow_tri_normal_z_after": nz_after,
        "face_flipped": bool(nz_before > 0.0 and nz_after < 0.0),
        "creates_coplanar_fold_overlap": overlaps_neighbor,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--main-cli", required=True)
    ap.add_argument("--q7b-cli", required=True)
    ap.add_argument("--final-cli", required=True)
    ap.add_argument("--work", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    main_cli = Path(args.main_cli)
    q7b_cli = Path(args.q7b_cli)
    final_cli = Path(args.final_cli)
    work = Path(args.work)
    work.mkdir(parents=True, exist_ok=True)
    out_p = Path(args.out)
    res: dict[str, Any] = json.loads(out_p.read_text(encoding="utf-8")) if out_p.is_file() else {}

    E.check_load()

    # 1. Post-fix B1 & B2 on final_cli (comparing against main_cli & q7b_cli)
    if "B1_postfix" not in res:
        print("[1] Running B1 post-fix winding checks on final_cli...", flush=True)
        b1d = work / "b1_post"
        b1d.mkdir(parents=True, exist_ok=True)
        Vo, Fo = A.make_uv_sphere(1.0, 28, 56, invert=True)
        Vi, Fi = A.make_uv_sphere(0.96, 28, 56, invert=False)
        p_in_out = b1d / "inside_out_hollow.ply"
        E.write_ascii_ply_f64(p_in_out, *A.concat_meshes([(Vo, Fo), (Vi, Fi)]))

        Va, Fa = A.make_uv_sphere(1.0, 28, 56, center=(0.0, 0.0, 0.0), invert=False)
        Vb, Fb = A.make_uv_sphere(1.0, 28, 56, center=(2.03, 0.0, 0.0), invert=True)
        p_mixed = b1d / "mixed_adjacent_spheres.ply"
        E.write_ascii_ply_f64(p_mixed, *A.concat_meshes([(Va, Fa), (Vb, Fb)]))

        Vc, Fc = A.make_uv_sphere(1.0, 28, 56, invert=False)
        Fc_chk = Fc.copy()
        Fc_chk[1::2] = Fc_chk[1::2][:, [0, 2, 1]]
        p_chk = b1d / "checkerboard_sphere.ply"
        E.write_ascii_ply_f64(p_chk, Vc, Fc_chk)

        p_inv1 = b1d / "single_inside_out_sphere.ply"
        E.write_ascii_ply_f64(p_inv1, Vo, Fo)

        res["B1_postfix"] = {
            "checkerboard_sphere": {
                "main": run_single(main_cli, p_chk, p_chk, b1d / "chk_main", 800, allow_open=True),
                "q7b": run_single(q7b_cli, p_chk, p_chk, b1d / "chk_q7b", 800, allow_open=True),
                "final": run_single(final_cli, p_chk, p_chk, b1d / "chk_final", 800, allow_open=True),
            },
            "inside_out_hollow": {
                "final": run_single(final_cli, p_in_out, p_in_out, b1d / "ioh_final", 1200, allow_open=True),
            },
            "mixed_adjacent_spheres": {
                "final": run_single(final_cli, p_mixed, p_mixed, b1d / "mix_final", 1200, allow_open=True),
            },
            "single_inside_out_sphere": {
                "main": run_single(main_cli, p_inv1, p_inv1, b1d / "inv1_main", 800, allow_open=True),
                "final": run_single(final_cli, p_inv1, p_inv1, b1d / "inv1_final", 800, allow_open=True),
            },
        }
        res["B1_postfix"]["checkerboard_final_eq_main"] = (
            res["B1_postfix"]["checkerboard_sphere"]["main"]["obj_sha256"]
            == res["B1_postfix"]["checkerboard_sphere"]["final"]["obj_sha256"]
        )
        E.save_json(out_p, res)

    if "B2_postfix" not in res:
        print("[2] Running B2 post-fix sharp-edge near-zero normal checks on final_cli...", flush=True)
        b2d = work / "b2_post"
        b2d.mkdir(parents=True, exist_ok=True)
        pw1 = b2d / "razor_1deg.ply"
        E.write_ascii_ply_f64(pw1, *A.make_razor_wedge(half_angle_deg=0.5, nx=32, nz=32))
        pw2 = b2d / "razor_0p02deg.ply"
        E.write_ascii_ply_f64(pw2, *A.make_razor_wedge(half_angle_deg=0.01, nx=32, nz=32))
        res["B2_postfix"] = {
            "razor_1deg_final": run_single(final_cli, pw1, pw1, b2d / "r1_final", 600, allow_open=True),
            "razor_0p02deg_final": run_single(final_cli, pw2, pw2, b2d / "r2_final", 600, allow_open=True),
        }
        E.save_json(out_p, res)

    # 3. B5: separate_face_sharing synthetic proof + stage dump on ph-anthurium-botany-01 @ 1500
    if "B5_separate_face_sharing" not in res:
        print("[3] Running B5 separate_face_sharing analysis...", flush=True)
        b5d = work / "b5_post"
        b5d.mkdir(parents=True, exist_ok=True)
        anth_ply = Path("~/.cache/orch-tmp/fymesher/FYM-Q7bv-validate-quad-fold-fix.1/table_a_work/saved_s17/ph-anthurium-botany-01__input.ply").expanduser()
        stage_run = {}
        if anth_ply.is_file():
            stage_run = run_single(
                final_cli,
                anth_ply,
                anth_ply,
                b5d / "anth_1500_stages",
                1500,
                allow_open=True,
                debug_stages=True,
            )
        res["B5_separate_face_sharing"] = {
            "synthetic_160x_tol_probe": b5_synthetic_separate_face_sharing_sim(1e-5),
            "anthurium_1500_stages": stage_run,
        }
        E.save_json(out_p, res)

    # 4. C: buddha 10000 across all 3 seeds (17, 42, 7 via numpy default_rng) on q7b vs final
    if "C_buddha_3seeds" not in res:
        print("[4] Running Item C buddha 10000 across numpy default_rng seeds 17, 42, 7...", flush=True)
        cd = work / "c_3seeds"
        cd.mkdir(parents=True, exist_ok=True)
        bud_clean = Path("~/.cache/orch-tmp/fymesher/FYM-Q7bv-validate-quad-fold-fix.1/attacks_q7b/c_buddha/buddha_clean.glb").expanduser()
        if not bud_clean.is_file():
            bud_raw = Path(os.path.expanduser("~/.cache/fymesher-bench/raw/stanford-happy-buddha/happy_vrip.ply"))
            bud_clean = cd / "buddha_clean.glb"
            E.run_cli(final_cli, ["clean", str(bud_raw), "-o", str(bud_clean), "--params", '{"close":"outer"}'], timeout_s=900)
        Vbu, Fbu = E.load_raw_exact_dedup(bud_clean)
        ref_ply = cd / "buddha_ref.ply"
        E.write_ascii_ply_f64(ref_ply, Vbu, Fbu)
        c_out: dict[str, Any] = {"q7b": {}, "final": {}}
        for s in (17, 42, 7):
            Vs, Fs = permute_np_rng(Vbu, Fbu, s)
            sp = cd / f"buddha_nprng_{s}.ply"
            E.write_ascii_ply_f64(sp, Vs, Fs)
            print(f"  buddha 10000 seed={s} q7b...", flush=True)
            c_out["q7b"][str(s)] = run_single(q7b_cli, sp, ref_ply, cd / f"q7b_s{s}", 10000)
            print(f"  buddha 10000 seed={s} final...", flush=True)
            c_out["final"][str(s)] = run_single(final_cli, sp, ref_ply, cd / f"final_s{s}", 10000)
            shutil.rmtree(cd / f"q7b_s{s}", ignore_errors=True)
            shutil.rmtree(cd / f"final_s{s}", ignore_errors=True)
        res["C_buddha_3seeds"] = c_out
        E.save_json(out_p, res)

    # 5. Switch check: --params '{"extract":{"oriented_projection":false}}' on t10k-34785-spiral-bevel-gear @ 5000 & ph-anthurium-botany-01 @ 1500
    if "switch_oriented_projection_false" not in res:
        print("[5] Running switch check (--params '{\"extract\":{\"oriented_projection\":false}}')...", flush=True)
        swd = work / "switch_chk"
        swd.mkdir(parents=True, exist_ok=True)
        gear_src = Path(os.path.expanduser("~/.cache/fymesher-bench/raw/t10k-34785-spiral-bevel-gear/34785.stl"))
        if not gear_src.is_file():
            # look up path from preregistered_16.json
            pr = json.loads((HERE / "preregistered_16.json").read_text(encoding="utf-8"))
            for m in pr["models"]:
                if m["id"] == "t10k-34785-spiral-bevel-gear":
                    gear_src = Path(os.path.expanduser(m["path"]))
        Vg, Fg = E.load_raw_exact_dedup(gear_src)
        gear_ref = swd / "gear_ref.ply"
        E.write_ascii_ply_f64(gear_ref, Vg, Fg)
        gear_sw = {}
        for s in (17, 42, 7):
            Vs, Fs = E.permute_mesh(Vg, Fg, s)
            sp = swd / f"gear_s{s}.ply"
            E.write_ascii_ply_f64(sp, Vs, Fs)
            gear_sw[str(s)] = run_single(
                final_cli,
                sp,
                gear_ref,
                swd / f"gear_off_s{s}",
                5000,
                params_json='{"extract":{"oriented_projection":false}}',
            )
        anth_ply = Path("~/.cache/orch-tmp/fymesher/FYM-Q7bv-validate-quad-fold-fix.1/table_a_work/saved_s17/ph-anthurium-botany-01__input.ply").expanduser()
        anth_sw = {}
        if anth_ply.is_file():
            anth_sw["17"] = run_single(
                final_cli,
                anth_ply,
                anth_ply,
                swd / "anth_off_s17",
                1500,
                allow_open=True,
                params_json='{"extract":{"oriented_projection":false}}',
            )
        res["switch_oriented_projection_false"] = {
            "t10k-34785-spiral-bevel-gear_5000": gear_sw,
            "ph-anthurium-botany-01_1500": anth_sw,
        }
        E.save_json(out_p, res)

    print("[post_attacks_q7bv] All done.", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
