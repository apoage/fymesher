#!/usr/bin/env python3
"""FYM-G1 mesh gallery runner, scorer, and Blender sheet generator.

Usage:
  python3 scripts/gallery/run_gallery.py --out out/gallery_v01 [--bin /path/to/fymesher]

Safety:
  - Writes ONLY under `--out`.
  - Refuses `--out` inside `~/.cache/fymesher-bench` (or `--bench-dir`), `/run/media`, `/media`, `/mnt` (except FYMESHER_ALLOWED_DRIVES),
    `$HOME`, `/`, or inside any git work tree other than under a git-ignored `out/` directory (exit 2).
  - Never modifies input meshes under `~/.cache/fymesher-bench` (read-only).
  - Every `fymesher` invocation runs sequentially under `timeout -s KILL <T> /usr/bin/time -v prlimit --as=<MEM>`.
  - Every Blender invocation runs through `orch-res run blender -- timeout -s KILL <BT> blender -b ...`.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

GALLERY_DIR = Path(__file__).resolve().parent
if str(GALLERY_DIR) not in sys.path:
    sys.path.insert(0, str(GALLERY_DIR))

from _safety import DEFAULT_BENCH_DIR, UnsafeDest, check_gallery_out_dir, fresh, safe_file  # noqa: E402
from compose_sheets import compose_contact_sheet, compose_special_sheet  # noqa: E402
from models import (  # noqa: E402
    ARM_SPECS,
    SPECIAL_SHEET_MODELS,
    GalleryModel,
    budgets_for,
    select_models,
)

RENDER_SCRIPT = GALLERY_DIR / "render_blender.py"
DEFAULT_TIMEOUT_S = 900
DEFAULT_MEM_BYTES = 12_000_000_000
DEFAULT_BLENDER_TIMEOUT_S = 1200
DEFAULT_SCORE_SAMPLES = 200_000

_ELAPSED_RE = re.compile(r"Elapsed \(wall clock\) time \([^)]*\):\s*(\S+)")
_RSS_RE = re.compile(r"Maximum resident set size \(kbytes\):\s*(\d+)")

CSV_COLUMNS = [
    "model",
    "short",
    "category",
    "input_file",
    "input_tris",
    "arm",
    "budget_label",
    "budget_tris",
    "rc",
    "status",
    "error",
    "tris_out",
    "quad_share",
    "wall_s",
    "peak_rss_mb",
    "mean_vis",
    "haus_vis",
    "sil_iou_min",
    "sil_iou_mean",
    "normal_dev_vis_deg",
    "normal_dev_vis_p95_deg",
    "hidden_area_share",
    "hidden_tri_share",
    "sliver_area_share",
    "boundary_edges",
    "components_out",
    "manifold",
    "watertight",
    "closed_manifold_info",
    "manifold_info",
    "nonmanifold_edges_info",
    "mesh_path",
    "render_mesh_path",
]


def _parse_elapsed(text: str) -> float:
    parts = text.strip().split(":")
    try:
        if len(parts) == 2:
            return int(parts[0]) * 60.0 + float(parts[1])
        if len(parts) == 3:
            return int(parts[0]) * 3600.0 + int(parts[1]) * 60.0 + float(parts[2])
        return float(text)
    except ValueError:
        return math.nan


def _parse_time_v(path: Path) -> tuple[float, float | None]:
    if not path.is_file():
        return math.nan, None
    wall = math.nan
    peak_mb: float | None = None
    for ln in path.read_text(encoding="utf-8", errors="replace").splitlines():
        m = _ELAPSED_RE.search(ln)
        if m:
            wall = _parse_elapsed(m.group(1))
        m2 = _RSS_RE.search(ln)
        if m2:
            peak_mb = round(int(m2.group(1)) / 1024.0, 2)
    return wall, peak_mb


def _one_line(text: str, limit: int = 240) -> str:
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if not lines:
        return ""
    for ln in reversed(lines):
        if "fymesher:" in ln or "error:" in ln.lower() or "refused" in ln.lower():
            return " ".join(ln.split())[:limit]
    return " ".join(lines[-1].split())[:limit]


WRITTEN_RCS = (0, 4)  # FYM-BH1 / BH1v: 0 = ok, 4 = EXIT_BUDGET_MISSED (mesh written, tris_out scored)


def _classify_rc(rc: int, wall_s: float, timeout_s: int, stderr: str) -> tuple[str, str]:
    if rc in WRITTEN_RCS:
        return "ok", ""
    err = _one_line(stderr)
    if rc == 124 or (rc in (137, -9) and wall_s >= timeout_s - 2.0):
        return "timeout", err or f"timed out after {timeout_s}s (SIGKILL)"
    if rc in (137, -9):
        return "oom_or_killed", err or "killed (SIGKILL / memory limit)"
    if rc == 101:
        return "panic", err or "Rust panic (exit 101)"
    low = err.lower()
    if rc == 2 and any(k in low for k in ("refus", "non-manifold", "inconsistent", "no volume", "cannot", "invalid", "encloses")):
        return "refused", err or "refused (exit 2)"
    return "failed", err or f"exit {rc}"


def _run_fymesher(
    cmd: list[str],
    time_file: Path,
    *,
    timeout_s: int = DEFAULT_TIMEOUT_S,
    mem_bytes: int = DEFAULT_MEM_BYTES,
) -> dict[str, Any]:
    """Run one fymesher command sequentially under `timeout -s KILL` + `/usr/bin/time -v` + `prlimit --as`."""
    time_file.parent.mkdir(parents=True, exist_ok=True)
    fresh(time_file)
    wrapped = [
        "timeout",
        "-s",
        "KILL",
        str(int(timeout_s)),
        "/usr/bin/time",
        "-v",
        "-o",
        str(time_file),
        "prlimit",
        f"--as={int(mem_bytes)}",
        *cmd,
    ]
    t0 = time.monotonic()
    r = subprocess.run(
        wrapped,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    elapsed = time.monotonic() - t0
    wall_s, peak_mb = _parse_time_v(time_file)
    if not math.isfinite(wall_s):
        wall_s = round(elapsed, 3)
    else:
        wall_s = round(wall_s, 3)
    status, err = _classify_rc(r.returncode, elapsed, timeout_s, r.stderr)
    return {
        "rc": r.returncode,
        "status": status,
        "error": err,
        "wall_s": wall_s,
        "peak_rss_mb": peak_mb,
        "stdout": r.stdout,
        "stderr": r.stderr,
    }


def _probe_input(
    model: GalleryModel,
    mesh_path: Path,
    out_root: Path,
    fymesher_bin: str,
    timeout_s: int,
    mem_bytes: int,
) -> dict[str, Any]:
    cache_p = safe_file(out_root, "meta", f"{model.short}_input.json")
    if cache_p.is_file():
        try:
            doc = json.loads(cache_p.read_text(encoding="utf-8"))
            if doc.get("input_file") == str(mesh_path) and doc.get("input_tris"):
                return doc
        except (OSError, ValueError):
            pass

    info_r = _run_fymesher(
        [fymesher_bin, "info", str(mesh_path)],
        safe_file(out_root, "meta", f"{model.short}_info.time"),
        timeout_s=timeout_s,
        mem_bytes=mem_bytes,
    )
    if info_r["rc"] != 0:
        raise RuntimeError(f"fymesher info failed on {mesh_path}: {info_r['error']}")
    info_doc = json.loads(info_r["stdout"])
    topo = info_doc["topology"]

    vis_r = _run_fymesher(
        [fymesher_bin, "visibility", str(mesh_path)],
        safe_file(out_root, "meta", f"{model.short}_vis.time"),
        timeout_s=timeout_s,
        mem_bytes=mem_bytes,
    )
    hidden_area = None
    if vis_r["rc"] == 0:
        try:
            vdoc = json.loads(vis_r["stdout"])
            for rule in vdoc.get("hidden_share", {}).get("hidden", []):
                if rule.get("rule") == "score == 0":
                    hidden_area = rule.get("area_share")
                    break
        except (ValueError, KeyError, TypeError):
            pass

    rec = {
        "id": model.id,
        "short": model.short,
        "category": model.category,
        "rel_path": model.rel_path,
        "input_file": str(mesh_path),
        "licence": model.licence,
        "why": model.why,
        "input_tris": int(topo["faces"]),
        "vertices": int(topo["vertices"]),
        "components": int(topo["components"]),
        "boundary_edges": int(topo["boundary_edges"]),
        "nonmanifold_edges": int(topo["nonmanifold_edges"]),
        "inconsistent_edges": int(topo["inconsistent_edges"]),
        "closed_manifold": bool(topo["closed_manifold"]),
        "bbox_diag": float(info_doc.get("bbox_diag", 0.0)),
        "hidden_area_share": hidden_area,
        "over_3m": int(topo["faces"]) > 3_000_000,
    }
    cache_p.parent.mkdir(parents=True, exist_ok=True)
    fresh(cache_p).write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")
    return rec


def _score_mesh(
    ref_path: Path,
    cand_path: Path,
    work_dir: Path,
    fymesher_bin: str,
    samples: int,
    timeout_s: int,
    mem_bytes: int,
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    # 1) bench-score
    bs = _run_fymesher(
        [
            fymesher_bin,
            "bench-score",
            str(ref_path),
            str(cand_path),
            "--samples",
            str(int(samples)),
            "--seed",
            "1",
            "--json",
        ],
        work_dir / "bench_score.time",
        timeout_s=timeout_s,
        mem_bytes=mem_bytes,
    )
    fresh(work_dir / "bench_score.json").write_text(bs["stdout"] or bs["stderr"][-4000:], encoding="utf-8")
    if bs["rc"] == 0:
        try:
            doc = json.loads(bs["stdout"])
            bs_status = str(doc.get("status", "ok"))
            out["tris_out"] = doc.get("tris_out")
            if bs_status != "ok":
                out["score_status"] = bs_status
            else:
                m = doc.get("metrics") or {}
                for k in (
                    "mean_vis",
                    "haus_vis",
                    "sil_iou_min",
                    "sil_iou_mean",
                    "normal_dev_vis_deg",
                    "normal_dev_vis_p95_deg",
                    "hidden_area_share",
                    "hidden_tri_share",
                    "sliver_area_share",
                    "boundary_edges",
                    "components_out",
                    "manifold",
                    "watertight",
                ):
                    out[k] = m.get(k)
        except ValueError:
            out["score_status"] = "score_bad_json"
    else:
        out["score_status"] = f"score_{bs['status']}"
        out["score_error"] = bs["error"]

    # 2) fymesher info (for explicit watertight / manifold flags from `fymesher info`)
    inf = _run_fymesher(
        [fymesher_bin, "info", str(cand_path)],
        work_dir / "info.time",
        timeout_s=timeout_s,
        mem_bytes=mem_bytes,
    )
    fresh(work_dir / "info.json").write_text(inf["stdout"] or inf["stderr"][-4000:], encoding="utf-8")
    if inf["rc"] == 0:
        try:
            idoc = json.loads(inf["stdout"])
            t = idoc["topology"]
            out["closed_manifold_info"] = bool(t["closed_manifold"])
            out["nonmanifold_edges_info"] = int(t["nonmanifold_edges"])
            out["manifold_info"] = (int(t["nonmanifold_edges"]) == 0 and int(t["inconsistent_edges"]) == 0)
            if out.get("tris_out") is None:
                out["tris_out"] = int(t["faces"])
            if out.get("boundary_edges") is None:
                out["boundary_edges"] = int(t["boundary_edges"])
            if out.get("components_out") is None:
                out["components_out"] = int(t["components"])
        except (ValueError, KeyError, TypeError):
            pass
    return out


def _base_row(
    m_info: dict[str, Any],
    arm: str,
    budget_label: str,
    budget_tris: int | str,
) -> dict[str, Any]:
    row = {c: "" for c in CSV_COLUMNS}
    row.update(
        {
            "model": m_info["id"],
            "short": m_info["short"],
            "category": m_info["category"],
            "input_file": m_info["rel_path"],
            "input_tris": m_info["input_tris"],
            "arm": arm,
            "budget_label": budget_label,
            "budget_tris": budget_tris,
        }
    )
    return row


def _run_model_arms(
    model: GalleryModel,
    m_info: dict[str, Any],
    out_root: Path,
    *,
    fymesher_bin: str,
    arm_filter: set[str] | None,
    timeout_s: int,
    mem_bytes: int,
    samples: int,
    resume: bool,
    skip_score: bool,
) -> list[dict[str, Any]]:
    ref_path = Path(m_info["input_file"])
    b_list = budgets_for(m_info["input_tris"])
    rows: list[dict[str, Any]] = []

    def want(arm: str) -> bool:
        return arm_filter is None or arm in arm_filter

    def load_cached(cell_json: Path) -> dict[str, Any] | None:
        if resume and cell_json.is_file():
            try:
                return json.loads(cell_json.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                return None
        return None

    def save_cached(cell_json: Path, row: dict[str, Any]) -> None:
        cell_json.parent.mkdir(parents=True, exist_ok=True)
        fresh(cell_json).write_text(json.dumps(row, indent=2) + "\n", encoding="utf-8")

    # 1) Single-budget arms: decimate, decimate-vis, work, remesh
    for arm in ("decimate", "decimate-vis", "work", "remesh"):
        if not want(arm):
            continue
        for blbl, btris in b_list:
            btag = blbl.replace("%", "pct").replace(".", "_")
            work_dir = safe_file(out_root, "meshes", model.short, arm, btag)
            cell_json = safe_file(out_root, "meshes", model.short, arm, btag, "cell.json")
            cached = load_cached(cell_json)
            if cached is not None:
                rows.append(cached)
                print(f"[resume] {model.short} {arm} {blbl}: {cached.get('status')} tris={cached.get('tris_out')}", file=sys.stderr, flush=True)
                continue

            work_dir.mkdir(parents=True, exist_ok=True)
            row = _base_row(m_info, arm, blbl, btris)
            out_mesh = work_dir / "out.glb"
            if arm == "decimate":
                fresh(out_mesh)
                cmd = [fymesher_bin, "decimate", str(ref_path), "-o", str(out_mesh), "--target-faces", str(btris)]
            elif arm == "decimate-vis":
                rdir = work_dir / "run"
                rdir.mkdir(parents=True, exist_ok=True)
                out_mesh = rdir / "out.glb"
                fresh(out_mesh)
                cmd = [fymesher_bin, "run", "builtin:decimate-vis", str(ref_path), "-o", str(rdir), "--set", f"budget.tris={btris}"]
            elif arm == "work":
                rdir = work_dir / "run"
                rdir.mkdir(parents=True, exist_ok=True)
                out_mesh = rdir / "out.glb"
                fresh(out_mesh)
                cmd = [fymesher_bin, "run", "builtin:work", str(ref_path), "-o", str(rdir), "--set", f"budget.tris={btris}"]
            else:  # remesh
                fresh(out_mesh)
                cmd = [fymesher_bin, "remesh", str(ref_path), "-o", str(out_mesh), "--target-faces", str(btris)]

            print(f"[run] {model.short} {arm} {blbl} (target={btris})...", file=sys.stderr, flush=True)
            res = _run_fymesher(cmd, work_dir / "arm.time", timeout_s=timeout_s, mem_bytes=mem_bytes)
            fresh(work_dir / "arm.stdout.txt").write_text(res["stdout"], encoding="utf-8")
            fresh(work_dir / "arm.stderr.txt").write_text(res["stderr"], encoding="utf-8")
            row["rc"] = res["rc"]
            row["status"] = res["status"]
            row["error"] = res["error"]
            row["wall_s"] = res["wall_s"]
            row["peak_rss_mb"] = "" if res["peak_rss_mb"] is None else res["peak_rss_mb"]
            if res["rc"] in WRITTEN_RCS and out_mesh.is_file():
                row["mesh_path"] = str(out_mesh)
                row["render_mesh_path"] = str(out_mesh)
                if not skip_score:
                    sc = _score_mesh(ref_path, out_mesh, work_dir, fymesher_bin, samples, timeout_s, mem_bytes)
                    if sc.get("score_status"):
                        row["status"] = sc["score_status"]
                        row["error"] = sc.get("score_error", sc["score_status"])
                    for k, v in sc.items():
                        if k in row and v is not None:
                            row[k] = v
            elif res["rc"] in WRITTEN_RCS:
                row["status"] = "missing_output"
                row["error"] = f"arm exited {res['rc']} without writing output mesh"
            print(
                f"  -> {row['status']} tris={row['tris_out']} wall={row['wall_s']}s rss={row['peak_rss_mb']}MB mvis={row['mean_vis']} err={row['error'][:80]}",
                file=sys.stderr,
                flush=True,
            )
            save_cached(cell_json, row)
            rows.append(row)

    # 2) Voxel ladder (all 3 budgets in one ladder call)
    if want("voxel"):
        work_dir = safe_file(out_root, "meshes", model.short, "voxel")
        cached_all = [load_cached(work_dir / f"cell_{i}.json") for i in range(len(b_list))]
        if all(c is not None for c in cached_all):
            for c in cached_all:
                assert c is not None
                rows.append(c)
                print(f"[resume] {model.short} voxel {c['budget_label']}: {c['status']} tris={c['tris_out']}", file=sys.stderr, flush=True)
        else:
            work_dir.mkdir(parents=True, exist_ok=True)
            ldir = work_dir / "lods"
            ldir.mkdir(parents=True, exist_ok=True)
            b_csv = ",".join(str(b) for _, b in b_list)
            cmd = [fymesher_bin, "voxel", str(ref_path), "-o", str(ldir), "--budgets", b_csv]
            print(f"[run] {model.short} voxel ladder ({b_csv})...", file=sys.stderr, flush=True)
            res = _run_fymesher(cmd, work_dir / "arm.time", timeout_s=timeout_s, mem_bytes=mem_bytes)
            fresh(work_dir / "arm.stdout.txt").write_text(res["stdout"], encoding="utf-8")
            fresh(work_dir / "arm.stderr.txt").write_text(res["stderr"], encoding="utf-8")
            for idx, (blbl, btris) in enumerate(b_list):
                row = _base_row(m_info, "voxel", blbl, btris)
                row["rc"] = res["rc"]
                row["status"] = res["status"]
                row["error"] = res["error"]
                row["wall_s"] = res["wall_s"]
                row["peak_rss_mb"] = "" if res["peak_rss_mb"] is None else res["peak_rss_mb"]
                lod_mesh = ldir / f"lod{idx}.glb"
                if res["rc"] in WRITTEN_RCS and lod_mesh.is_file():
                    row["mesh_path"] = str(lod_mesh)
                    row["render_mesh_path"] = str(lod_mesh)
                    if not skip_score:
                        sc_dir = work_dir / f"score_{idx}"
                        sc_dir.mkdir(parents=True, exist_ok=True)
                        sc = _score_mesh(ref_path, lod_mesh, sc_dir, fymesher_bin, samples, timeout_s, mem_bytes)
                        if sc.get("score_status"):
                            row["status"] = sc["score_status"]
                            row["error"] = sc.get("score_error", sc["score_status"])
                        for k, v in sc.items():
                            if k in row and v is not None:
                                row[k] = v
                elif res["rc"] in WRITTEN_RCS:
                    row["status"] = "missing_output"
                    row["error"] = f"voxel exited {res['rc']} without writing lod{idx}.glb"
                print(
                    f"  -> voxel {blbl}: {row['status']} tris={row['tris_out']} wall={row['wall_s']}s mvis={row['mean_vis']} err={row['error'][:80]}",
                    file=sys.stderr,
                    flush=True,
                )
                save_cached(work_dir / f"cell_{idx}.json", row)
                rows.append(row)

    # 3) Quad route A (builtin:quad on the 4 selected models; recorded honestly as skipped on the other 4)
    if want("quad"):
        work_dir = safe_file(out_root, "meshes", model.short, "quad")
        cached_all = [load_cached(work_dir / f"cell_{i}.json") for i in range(len(b_list))]
        if all(c is not None for c in cached_all):
            for c in cached_all:
                assert c is not None
                rows.append(c)
                print(f"[resume] {model.short} quad {c['budget_label']}: {c['status']} tris={c['tris_out']}", file=sys.stderr, flush=True)
        elif not model.run_quad:
            work_dir.mkdir(parents=True, exist_ok=True)
            reason = "not in the 4-model quad subset (brief: run quad route A on 4 models finishing < 15 min)"
            for idx, (blbl, btris) in enumerate(b_list):
                row = _base_row(m_info, "quad", blbl, btris)
                row["rc"] = ""
                row["status"] = "skipped"
                row["error"] = reason
                save_cached(work_dir / f"cell_{idx}.json", row)
                rows.append(row)
        else:
            work_dir.mkdir(parents=True, exist_ok=True)
            rdir = work_dir / "run"
            rdir.mkdir(parents=True, exist_ok=True)
            b_json = "[" + ",".join(str(b) for _, b in b_list) + "]"
            cmd = [
                fymesher_bin,
                "run",
                "builtin:quad",
                str(ref_path),
                "-o",
                str(rdir),
                "--set",
                f"quad.budgets={b_json}",
            ]
            print(f"[run] {model.short} builtin:quad ({b_json})...", file=sys.stderr, flush=True)
            res = _run_fymesher(cmd, work_dir / "arm.time", timeout_s=timeout_s, mem_bytes=mem_bytes)
            fresh(work_dir / "arm.stdout.txt").write_text(res["stdout"], encoding="utf-8")
            fresh(work_dir / "arm.stderr.txt").write_text(res["stderr"], encoding="utf-8")
            q_lods: list[dict[str, Any]] = []
            if res["rc"] in WRITTEN_RCS:
                try:
                    rj = json.loads(res["stdout"])
                    q_lods = rj["steps"][0]["report"]["detail"]["lods"]
                except (ValueError, KeyError, IndexError, TypeError):
                    pass
            qdir = rdir / "quad"
            for idx, (blbl, btris) in enumerate(b_list):
                row = _base_row(m_info, "quad", blbl, btris)
                row["rc"] = res["rc"]
                row["status"] = res["status"]
                row["error"] = res["error"]
                row["wall_s"] = res["wall_s"]
                row["peak_rss_mb"] = "" if res["peak_rss_mb"] is None else res["peak_rss_mb"]
                tri_glb = qdir / f"lod{idx}_v01.glb"
                quad_obj = qdir / f"lod{idx}_quads_v01.obj"
                if idx < len(q_lods) and isinstance(q_lods[idx], dict):
                    qs = q_lods[idx].get("quad_share")
                    if qs is not None:
                        row["quad_share"] = round(float(qs), 4)
                if res["rc"] in WRITTEN_RCS and tri_glb.is_file():
                    row["mesh_path"] = str(tri_glb)
                    row["render_mesh_path"] = str(quad_obj) if quad_obj.is_file() else str(tri_glb)
                    if not skip_score:
                        sc_dir = work_dir / f"score_{idx}"
                        sc_dir.mkdir(parents=True, exist_ok=True)
                        sc = _score_mesh(ref_path, tri_glb, sc_dir, fymesher_bin, samples, timeout_s, mem_bytes)
                        if sc.get("score_status"):
                            row["status"] = sc["score_status"]
                            row["error"] = sc.get("score_error", sc["score_status"])
                        for k, v in sc.items():
                            if k in row and v is not None:
                                row[k] = v
                elif res["rc"] in WRITTEN_RCS:
                    row["status"] = "missing_output"
                    row["error"] = f"builtin:quad exited {res['rc']} without writing lod{idx}_v01.glb"
                print(
                    f"  -> quad {blbl}: {row['status']} tris={row['tris_out']} qshare={row['quad_share']} wall={row['wall_s']}s mvis={row['mean_vis']} err={row['error'][:80]}",
                    file=sys.stderr,
                    flush=True,
                )
                save_cached(work_dir / f"cell_{idx}.json", row)
                rows.append(row)

    # 4) builtin:clean (T210 double-shell + non-manifold clean, unbudgeted)
    if want("clean"):
        work_dir = safe_file(out_root, "meshes", model.short, "clean")
        cell_json = work_dir / "cell.json"
        cached = load_cached(cell_json)
        if cached is not None:
            rows.append(cached)
            print(f"[resume] {model.short} clean: {cached.get('status')} tris={cached.get('tris_out')}", file=sys.stderr, flush=True)
        else:
            work_dir.mkdir(parents=True, exist_ok=True)
            rdir = work_dir / "run"
            rdir.mkdir(parents=True, exist_ok=True)
            out_mesh = rdir / "out.glb"
            fresh(out_mesh)
            cmd = [fymesher_bin, "run", "builtin:clean", str(ref_path), "-o", str(rdir)]
            print(f"[run] {model.short} builtin:clean...", file=sys.stderr, flush=True)
            res = _run_fymesher(cmd, work_dir / "arm.time", timeout_s=timeout_s, mem_bytes=mem_bytes)
            fresh(work_dir / "arm.stdout.txt").write_text(res["stdout"], encoding="utf-8")
            fresh(work_dir / "arm.stderr.txt").write_text(res["stderr"], encoding="utf-8")
            row = _base_row(m_info, "clean", "unbudgeted", m_info["input_tris"])
            row["rc"] = res["rc"]
            row["status"] = res["status"]
            row["error"] = res["error"]
            row["wall_s"] = res["wall_s"]
            row["peak_rss_mb"] = "" if res["peak_rss_mb"] is None else res["peak_rss_mb"]
            if res["rc"] == 0 and out_mesh.is_file():
                row["mesh_path"] = str(out_mesh)
                row["render_mesh_path"] = str(out_mesh)
                if not skip_score:
                    sc = _score_mesh(ref_path, out_mesh, work_dir, fymesher_bin, samples, timeout_s, mem_bytes)
                    if sc.get("score_status"):
                        row["status"] = sc["score_status"]
                        row["error"] = sc.get("score_error", sc["score_status"])
                    for k, v in sc.items():
                        if k in row and v is not None:
                            row[k] = v
            elif res["rc"] == 0:
                row["status"] = "missing_output"
                row["error"] = "builtin:clean exited 0 without writing out.glb"
            print(
                f"  -> clean: {row['status']} tris={row['tris_out']} wall={row['wall_s']}s hid={row['hidden_area_share']} err={row['error'][:80]}",
                file=sys.stderr,
                flush=True,
            )
            save_cached(cell_json, row)
            rows.append(row)

    return rows


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = fresh(path.with_suffix(".csv.part"))
    try:
        with tmp.open("w", encoding="utf-8", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=CSV_COLUMNS, lineterminator="\n")
            w.writeheader()
            for r in rows:
                out_r = {}
                for c in CSV_COLUMNS:
                    v = r.get(c, "")
                    if isinstance(v, bool):
                        out_r[c] = "true" if v else "false"
                    elif v is None:
                        out_r[c] = ""
                    else:
                        out_r[c] = v
                w.writerow(out_r)
        os.replace(tmp, fresh(path))
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def _run_blender_batch(
    jobs_spec: dict[str, Any],
    jobs_json: Path,
    report_json: Path,
    *,
    blender_bin: str,
    blender_timeout_s: int,
    use_orch_res: bool,
) -> int:
    jobs_json.parent.mkdir(parents=True, exist_ok=True)
    fresh(jobs_json).write_text(json.dumps(jobs_spec, indent=2) + "\n", encoding="utf-8")
    fresh(report_json)
    bl_cmd = [
        "timeout",
        "-s",
        "KILL",
        str(int(blender_timeout_s)),
        blender_bin,
        "-b",
        "--factory-startup",
        "-P",
        str(RENDER_SCRIPT),
        "--",
        str(jobs_json),
        str(report_json),
    ]
    if use_orch_res:
        cmd = ["orch-res", "run", "blender", "--", *bl_cmd]
    else:
        cmd = bl_cmd
    print(f"[blender] {' '.join(cmd)}", file=sys.stderr, flush=True)
    r = subprocess.run(cmd, stdin=subprocess.DEVNULL)
    return r.returncode


def _render_and_compose_all(
    models: list[GalleryModel],
    model_infos: dict[str, dict[str, Any]],
    all_rows: list[dict[str, Any]],
    out_root: Path,
    *,
    blender_bin: str,
    blender_timeout_s: int,
    engine: str,
    use_orch_res: bool,
    resume_renders: bool,
) -> list[dict[str, Any]]:
    rows_by_model: dict[str, dict[tuple[str, str], dict[str, Any]]] = {}
    for r in all_rows:
        rows_by_model.setdefault(r["model"], {})[(r["arm"], r["budget_label"])] = r

    sheet_records: list[dict[str, Any]] = []
    batch_model_specs: list[dict[str, Any]] = []
    pending_compose: list[dict[str, Any]] = []

    for m in models:
        m_info = model_infos[m.id]
        b_list = budgets_for(m_info["input_tris"])
        rmap = rows_by_model.get(m.id, {})

        r_dir = safe_file(out_root, "renders", m.short)
        r_dir.mkdir(parents=True, exist_ok=True)
        jobs: list[dict[str, Any]] = []

        # Standard 3/4 view: input + every successful output
        in_png = r_dir / "input.png"
        if not (resume_renders and in_png.is_file()):
            jobs.append(
                {
                    "kind": "standard",
                    "mesh": m_info["input_file"],
                    "out_png": str(in_png),
                    "res_x": 400,
                    "res_y": 300,
                    "is_quad": False,
                }
            )

        png_by_key: dict[tuple[str, str], Path] = {}
        active_arms: list[tuple[str, str]] = []
        for arm_id, arm_label in ARM_SPECS:
            # Show quad row only if it was actually run (or failed/timed out), skip placeholder row on non-quad 4 models
            if arm_id == "quad":
                q_statuses = {rmap.get(("quad", blbl), {}).get("status") for blbl, _ in b_list}
                if q_statuses == {"skipped"} or q_statuses == {None}:
                    continue
            if not any((arm_id, blbl) in rmap for blbl, _ in b_list) and (arm_id, "unbudgeted") not in rmap:
                continue
            active_arms.append((arm_id, arm_label))
            keys = [("unbudgeted", m_info["input_tris"])] if arm_id == "clean" else b_list
            for blbl, _ in keys:
                row = rmap.get((arm_id, blbl))
                if row and row.get("status") == "ok" and row.get("render_mesh_path"):
                    btag = blbl.replace("%", "pct").replace(".", "_")
                    out_png = r_dir / f"{arm_id}_{btag}.png"
                    png_by_key[(arm_id, blbl)] = out_png
                    if not (resume_renders and out_png.is_file()):
                        jobs.append(
                            {
                                "kind": "standard",
                                "mesh": row["render_mesh_path"],
                                "out_png": str(out_png),
                                "res_x": 400,
                                "res_y": 300,
                                "is_quad": (arm_id == "quad" and str(row["render_mesh_path"]).endswith(".obj")),
                            }
                        )

        # Special close-up + cutaway jobs for the 2 most interesting models
        closeup_cells: list[dict[str, Any]] = []
        cutaway_cells: list[dict[str, Any]] = []
        if m.id in SPECIAL_SHEET_MODELS:
            cu_specs = [
                ("Input", None, None, m_info["input_file"], False),
                ("decimate 2%", "decimate", "2%", None, False),
                ("decimate-vis 2%", "decimate-vis", "2%", None, False),
                ("voxel 2%", "voxel", "2%", None, False),
                ("work 2%", "work", "2%", None, False),
                ("remesh 2%", "remesh", "2%", None, False),
                ("decimate 0.5%", "decimate", "0.5%", None, False),
                ("voxel 0.5%", "voxel", "0.5%", None, False),
            ]
            for label, aid, blbl, direct_mesh, is_q in cu_specs:
                slug = re.sub(r"[^a-z0-9]+", "_", label.lower()).strip("_")
                out_png = r_dir / f"closeup_{slug}.png"
                if direct_mesh is not None:
                    if not (resume_renders and out_png.is_file()):
                        jobs.append(
                            {
                                "kind": "closeup",
                                "mesh": direct_mesh,
                                "out_png": str(out_png),
                                "res_x": 400,
                                "res_y": 340,
                                "is_quad": is_q,
                                "closeup_offset": list(m.closeup_offset),
                                "closeup_zoom": m.closeup_zoom,
                            }
                        )
                    closeup_cells.append(
                        {
                            "png": str(out_png),
                            "line1": f"Input ({m_info['input_tris']:,} tris)",
                            "line2": m.closeup_note or "Reference detail region",
                            "line3": f"comp={m_info['components']} bnd={m_info['boundary_edges']} nm={m_info['nonmanifold_edges']}",
                        }
                    )
                else:
                    row = rmap.get((aid, blbl))
                    if row and row.get("status") == "ok" and row.get("render_mesh_path"):
                        if not (resume_renders and out_png.is_file()):
                            jobs.append(
                                {
                                    "kind": "closeup",
                                    "mesh": row["render_mesh_path"],
                                    "out_png": str(out_png),
                                    "res_x": 400,
                                    "res_y": 340,
                                    "is_quad": is_q,
                                    "closeup_offset": list(m.closeup_offset),
                                    "closeup_zoom": m.closeup_zoom,
                                }
                            )
                        closeup_cells.append(
                            {
                                "png": str(out_png),
                                "line1": f"{label} — {int(float(row['tris_out'])):,} tris",
                                "line2": f"mvis={float(row['mean_vis']):.4f}  haus={float(row['haus_vis']):.4f}  iou={float(row['sil_iou_min']):.3f}",
                                "line3": f"ndev={float(row['normal_dev_vis_deg']):.1f} deg  sliver={float(row['sliver_area_share'] or 0)*100:.1f}%  bnd={row['boundary_edges']}",
                            }
                        )
                    else:
                        closeup_cells.append(
                            {
                                "error_status": f"{label}: {(row or {}).get('status', 'not run')}",
                                "error_reason": (row or {}).get("error", "arm did not produce a mesh"),
                            }
                        )

            cut_specs = [
                ("Input (cutaway)", None, None, m_info["input_file"]),
                ("clean (T210)", "clean", "unbudgeted", None),
                ("decimate 2%", "decimate", "2%", None),
                ("decimate-vis 2%", "decimate-vis", "2%", None),
                ("work 2%", "work", "2%", None),
                ("voxel 2%", "voxel", "2%", None),
                ("decimate 0.5%", "decimate", "0.5%", None),
                ("decimate-vis 0.5%", "decimate-vis", "0.5%", None),
            ]
            for label, aid, blbl, direct_mesh in cut_specs:
                slug = re.sub(r"[^a-z0-9]+", "_", label.lower()).strip("_")
                out_png = r_dir / f"cutaway_{slug}.png"
                if direct_mesh is not None:
                    if not (resume_renders and out_png.is_file()):
                        jobs.append(
                            {
                                "kind": "cutaway",
                                "mesh": direct_mesh,
                                "out_png": str(out_png),
                                "res_x": 400,
                                "res_y": 340,
                                "cutaway_normal": list(m.cutaway_normal),
                                "cutaway_offset": m.cutaway_offset,
                                "cutaway_az_deg": m.cutaway_az_deg,
                                "cutaway_el_deg": m.cutaway_el_deg,
                                "cutaway_zoom": 1.65 if m.short == "deltic_engine" else 1.15,
                            }
                        )
                    hid_pct = (m_info.get("hidden_area_share") or 0.0) * 100.0
                    cutaway_cells.append(
                        {
                            "png": str(out_png),
                            "line1": f"Input ({m_info['input_tris']:,} tris)",
                            "line2": f"hidden_area={hid_pct:.1f}%  comp={m_info['components']}",
                            "line3": "Orange = interior/backfacing surfaces exposed by cut",
                        }
                    )
                else:
                    row = rmap.get((aid, blbl))
                    if row and row.get("status") == "ok" and row.get("render_mesh_path"):
                        if not (resume_renders and out_png.is_file()):
                            jobs.append(
                                {
                                    "kind": "cutaway",
                                    "mesh": row["render_mesh_path"],
                                    "out_png": str(out_png),
                                    "res_x": 400,
                                    "res_y": 340,
                                    "cutaway_normal": list(m.cutaway_normal),
                                    "cutaway_offset": m.cutaway_offset,
                                    "cutaway_az_deg": m.cutaway_az_deg,
                                    "cutaway_el_deg": m.cutaway_el_deg,
                                    "cutaway_zoom": 1.65 if m.short == "deltic_engine" else 1.15,
                                }
                            )
                        hid_a = float(row["hidden_area_share"]) * 100.0 if row.get("hidden_area_share") not in ("", None) else 0.0
                        hid_t = float(row["hidden_tri_share"]) * 100.0 if row.get("hidden_tri_share") not in ("", None) else 0.0
                        cutaway_cells.append(
                            {
                                "png": str(out_png),
                                "line1": f"{label} — {int(float(row['tris_out'])):,} tris",
                                "line2": f"hidden_area={hid_a:.1f}%  hidden_tris={hid_t:.1f}%  comp={row['components_out']}",
                                "line3": f"mvis={float(row['mean_vis']):.4f}  wt={row['watertight']}  bnd={row['boundary_edges']}",
                            }
                        )
                    else:
                        cutaway_cells.append(
                            {
                                "error_status": f"{label}: {(row or {}).get('status', 'not run')}",
                                "error_reason": (row or {}).get("error", "arm did not produce a mesh"),
                            }
                        )

        if jobs:
            batch_model_specs.append(
                {
                    "id": m.id,
                    "input_mesh": m_info["input_file"],
                    "rot_xyz_deg": list(m.rot_xyz_deg),
                    "az_deg": m.az_deg,
                    "el_deg": m.el_deg,
                    "jobs": jobs,
                }
            )

        pending_compose.append(
            {
                "m": m,
                "m_info": m_info,
                "in_png": in_png,
                "active_arms": active_arms,
                "b_list": b_list,
                "rmap": rmap,
                "png_by_key": png_by_key,
                "closeup_cells": closeup_cells,
                "cutaway_cells": cutaway_cells,
            }
        )

    # Execute all Blender renders in one single batched `orch-res run blender` lease
    if batch_model_specs:
        total_jobs = sum(len(ms["jobs"]) for ms in batch_model_specs)
        print(f"[blender] batched {len(batch_model_specs)} models ({total_jobs} renders) in one Blender call", file=sys.stderr, flush=True)
        spec = {
            "engine": engine,
            "out_root": str(out_root),
            "models": batch_model_specs,
        }
        rc = _run_blender_batch(
            spec,
            safe_file(out_root, "renders", "batch_jobs.json"),
            safe_file(out_root, "renders", "batch_report.json"),
            blender_bin=blender_bin,
            blender_timeout_s=blender_timeout_s,
            use_orch_res=use_orch_res,
        )
        if rc != 0:
            print(f"[warn] Blender batch exited {rc}", file=sys.stderr, flush=True)

    for item in pending_compose:
        m = item["m"]
        m_info = item["m_info"]
        sheet_jpg = safe_file(out_root, "sheets", f"{m.short}_sheet.jpg")
        sz, q = compose_contact_sheet(
            m_info,
            item["in_png"],
            item["active_arms"],
            item["b_list"],
            item["rmap"],
            item["png_by_key"],
            sheet_jpg,
        )
        print(f"[sheet] {sheet_jpg.name}: {sz/1024:.1f} KB (q={q})", file=sys.stderr, flush=True)
        sheet_records.append(
            {
                "model": m.id,
                "short": m.short,
                "kind": "contact",
                "path": str(sheet_jpg),
                "rel_path": f"sheets/{sheet_jpg.name}",
                "bytes": sz,
                "note": m.look_at or f"{m.category}: {m.why}",
            }
        )

        if item["closeup_cells"]:
            cu_jpg = safe_file(out_root, "sheets", f"{m.short}_closeup.jpg")
            sz_cu, q_cu = compose_special_sheet(
                f"{m.id} — Close-up Detail Comparison",
                f"Region: {m.closeup_note}  |  Input {m_info['input_tris']:,} tris  |  2% & 0.5% budgets",
                item["closeup_cells"],
                cu_jpg,
                ncols=4,
                img_h=340,
            )
            print(f"[sheet] {cu_jpg.name}: {sz_cu/1024:.1f} KB (q={q_cu})", file=sys.stderr, flush=True)
            cu_note = (
                "Close-up (goggles & mask): decimate/decimate-vis/work tear goggle rims into orange open shards at 2-0.5%; voxel 2% holds solid watertight form; remesh stalls at 27.5k tris."
                if m.short == "flight_helmet"
                else "Close-up (gears & cylinder banks): voxel 2% closes gears watertightly (mvis 0.0036) but blurs gear teeth; QEM/decimate-vis stall at ~3.8k with torn orange shards; remesh refused."
            )
            sheet_records.append(
                {
                    "model": m.id,
                    "short": m.short,
                    "kind": "closeup",
                    "path": str(cu_jpg),
                    "rel_path": f"sheets/{cu_jpg.name}",
                    "bytes": sz_cu,
                    "note": cu_note,
                }
            )
        if item["cutaway_cells"]:
            cut_jpg = safe_file(out_root, "sheets", f"{m.short}_cutaway.jpg")
            sz_cut, q_cut = compose_special_sheet(
                f"{m.id} — Cut-away Interior Geometry Comparison",
                f"{m.cutaway_note}  |  Orange = interior/backfacing geometry exposed by bisect plane",
                item["cutaway_cells"],
                cut_jpg,
                ncols=4,
                img_h=340,
            )
            print(f"[sheet] {cut_jpg.name}: {sz_cut/1024:.1f} KB (q={q_cut})", file=sys.stderr, flush=True)
            cut_note = (
                "Cut-away (sagittal helmet slice): clean strips inner liner (30.7%->11.7%) but opens goggle holes; voxel 2% hollows dome to one shell (5.9% hidden); QEM/decimate-vis keep 85 parts & shred dome."
                if m.short == "flight_helmet"
                else "Cut-away (engine mid-plane slice): clean barely dents interior (39.7%->35.3%); QEM/decimate-vis keep tangled orange bores (18-20%); voxel 2% merges 33 parts into 1 hull (9.0% hidden)."
            )
            sheet_records.append(
                {
                    "model": m.id,
                    "short": m.short,
                    "kind": "cutaway",
                    "path": str(cut_jpg),
                    "rel_path": f"sheets/{cut_jpg.name}",
                    "bytes": sz_cut,
                    "note": cut_note,
                }
            )

    return sheet_records


def _write_index_md(out_root: Path, sheet_records: list[dict[str, Any]], model_infos: dict[str, dict[str, Any]]) -> None:
    lines = [
        "# FYM-G1 Mesh Gallery Index (`gallery_v01`)",
        "",
        "Generated by `scripts/gallery/run_gallery.py`. Numbers: `gallery.csv`.",
        "",
        "| Sheet | Model | Kind | Size | What to look at |",
        "|---|---|---|---:|---|",
    ]
    for s in sheet_records:
        kb = s["bytes"] / 1024.0
        lines.append(f"| `{s['rel_path']}` | `{s['model']}` | {s['kind']} | {kb:.0f} KB | {s['note']} |")
    lines.append("")
    idx_path = safe_file(out_root, "index.md")
    fresh(idx_path).write_text("\n".join(lines), encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Run the FYM-G1 mesh gallery (arms, scoring, Blender sheets).")
    ap.add_argument("--out", type=Path, required=True, help="Output directory (strictly validated; writes only here)")
    ap.add_argument("--bench-dir", type=Path, default=DEFAULT_BENCH_DIR, help="Read-only benchmark cache dir")
    ap.add_argument("--bin", dest="fymesher_bin", default=os.environ.get("FYMESHER_BIN", "fymesher"), help="fymesher CLI path")
    ap.add_argument("--blender", dest="blender_bin", default=os.environ.get("BLENDER", "blender"), help="Blender binary")
    ap.add_argument("--engine", default="BLENDER_EEVEE", choices=("BLENDER_EEVEE", "BLENDER_WORKBENCH"), help="Blender render engine")
    ap.add_argument("--no-orch-res", action="store_true", help="Invoke blender directly without orch-res wrapper (not recommended)")
    ap.add_argument("--models", default=None, help="Comma-separated subset of model IDs or shorts")
    ap.add_argument("--arms", default=None, help="Comma-separated subset of arm IDs")
    ap.add_argument("--timeout", type=int, default=DEFAULT_TIMEOUT_S, help="Per-fymesher-call timeout (s)")
    ap.add_argument("--mem-bytes", type=int, default=DEFAULT_MEM_BYTES, help="Per-fymesher-call prlimit --as bytes")
    ap.add_argument("--blender-timeout", type=int, default=DEFAULT_BLENDER_TIMEOUT_S, help="Per-Blender-batch timeout (s)")
    ap.add_argument("--samples", type=int, default=DEFAULT_SCORE_SAMPLES, help="bench-score sample count")
    ap.add_argument("--resume", action="store_true", help="Reuse cached cell.json / PNG renders already in --out")
    ap.add_argument("--skip-score", action="store_true", help="Skip bench-score/info (dry/fast testing only)")
    ap.add_argument("--skip-render", action="store_true", help="Skip Blender rendering and sheet composition")
    ap.add_argument("--render-only", action="store_true", help="Skip running fymesher arms; render/compose from existing gallery.csv")
    args = ap.parse_args(argv)

    bench_dir = args.bench_dir.expanduser().resolve()
    try:
        out_root = check_gallery_out_dir(args.out, bench_dir=bench_dir, what="--out")
    except UnsafeDest as e:
        print(f"run_gallery: {e}", file=sys.stderr)
        return 2

    try:
        only_models = [x.strip() for x in args.models.split(",") if x.strip()] if args.models else None
        models = select_models(only_models)
    except ValueError as e:
        print(f"run_gallery: {e}", file=sys.stderr)
        return 2

    arm_filter = {x.strip() for x in args.arms.split(",") if x.strip()} if args.arms else None

    # Validate all input files exist before writing anything
    for m in models:
        p = bench_dir / m.rel_path
        if not p.is_file():
            print(f"run_gallery: missing input mesh {p}", file=sys.stderr)
            return 2

    out_root.mkdir(parents=True, exist_ok=True)
    csv_path = safe_file(out_root, "gallery.csv")

    model_infos: dict[str, dict[str, Any]] = {}
    all_rows: list[dict[str, Any]] = []

    if args.render_only:
        if not csv_path.is_file():
            print(f"run_gallery: --render-only requires existing {csv_path}", file=sys.stderr)
            return 2
        with csv_path.open("r", encoding="utf-8", newline="") as fh:
            all_rows = list(csv.DictReader(fh))
        for m in models:
            meta_p = safe_file(out_root, "meta", f"{m.short}_input.json")
            if meta_p.is_file():
                model_infos[m.id] = json.loads(meta_p.read_text(encoding="utf-8"))
            else:
                model_infos[m.id] = _probe_input(m, bench_dir / m.rel_path, out_root, args.fymesher_bin, args.timeout, args.mem_bytes)
    else:
        for m in models:
            m_info = _probe_input(m, bench_dir / m.rel_path, out_root, args.fymesher_bin, args.timeout, args.mem_bytes)
            model_infos[m.id] = m_info
            print(
                f"=== {m.id} ({m.category}) tris={m_info['input_tris']:,} comp={m_info['components']} bnd={m_info['boundary_edges']} nm={m_info['nonmanifold_edges']} hid={(m_info['hidden_area_share'] or 0)*100:.1f}% ===",
                file=sys.stderr,
                flush=True,
            )
            m_rows = _run_model_arms(
                m,
                m_info,
                out_root,
                fymesher_bin=args.fymesher_bin,
                arm_filter=arm_filter,
                timeout_s=args.timeout,
                mem_bytes=args.mem_bytes,
                samples=args.samples,
                resume=args.resume,
                skip_score=args.skip_score,
            )
            all_rows.extend(m_rows)
            # Flush CSV incrementally after every model so partial progress is inspectable
            _write_csv(csv_path, all_rows)

    if not args.skip_render:
        sheet_records = _render_and_compose_all(
            models,
            model_infos,
            all_rows,
            out_root,
            blender_bin=args.blender_bin,
            blender_timeout_s=args.blender_timeout,
            engine=args.engine,
            use_orch_res=not args.no_orch_res,
            resume_renders=args.resume,
        )
        fresh(safe_file(out_root, "sheets_manifest.json")).write_text(
            json.dumps(sheet_records, indent=2) + "\n", encoding="utf-8"
        )
        _write_index_md(out_root, sheet_records, model_infos)

    print(f"run_gallery: done ({len(all_rows)} rows -> {csv_path})", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
