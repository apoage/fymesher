#!/usr/bin/env python3
"""FYM-M7 game 5-prop re-benchmark runner (geometry arms + router + game evaluation).

Calls the project's own tools in ~/game_props read-only (never copied, never modified).
All outputs go under --root (e.g. out/m7_v01) and temp work under $TMPDIR.
Every fymesher run uses `timeout -s KILL 900 prlimit --as=12000000000`, at most 2 in parallel.
Every Blender run executes one at a time via `orch-res run blender -- timeout -s KILL 900 ...`.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

FY_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(FY_ROOT / "tools"))
import glb_np  # noqa: E402
import m6_game_props_eval_v01 as EV  # noqa: E402

PROP_ORDER = ("shotgun", "shambler", "barrel", "cooler", "crate")
TABLE_PROP_ORDER = ("barrel", "crate", "cooler", "shotgun", "shambler")
ROUTER_TREE = FY_ROOT / "recipes" / "tree" / "router_v1.json"
ROUTE_PY = FY_ROOT / "scripts" / "router" / "route.py"
PY_VENV = (
    str(FY_ROOT / ".venv/bin/python")
    if (FY_ROOT / ".venv/bin/python").exists()
    else (
        os.path.expanduser("~/fymesher/.venv/bin/python")
        if os.path.exists(os.path.expanduser("~/fymesher/.venv/bin/python"))
        else sys.executable
    )
)
BLENDER = EV.BLENDER
ORCH_RES = shutil.which("orch-res") or os.path.expanduser("~/bin/orch-res")

FYM_TIMEOUT_S = 900
FYM_MEM_BYTES = 12_000_000_000
BLENDER_TIMEOUT_S = 900
ROUTE_TIME_CAP_S = 1800

_RSS_RE = re.compile(r"Maximum resident set size \(kbytes\):\s*(\d+)")


def arm_slug(arm: str) -> str:
    if arm.startswith("recipe:recipes/game/"):
        stem = Path(arm[len("recipe:"):]).stem
        return "game_" + stem
    if arm.startswith("builtin:"):
        return "builtin_" + arm[len("builtin:"):].replace("-", "_")
    return re.sub(r"[^A-Za-z0-9_]+", "_", arm).strip("_")


def load_router_pool() -> list[str]:
    tree = json.loads(ROUTER_TREE.read_text(encoding="utf-8"))
    return list(tree["fit"]["pool"])


def all_non_router_arms() -> list[tuple[str, str]]:
    """Return ordered list of (arm_spec, slug) for pool + extra 2(c) arms."""
    arms: list[tuple[str, str]] = []
    for a in load_router_pool():
        arms.append((a, arm_slug(a)))
    # Brief 2(c) extras (not in router_v1.json fit.pool)
    arms.append(("builtin:game-multipart", "builtin_game_multipart"))
    arms.append(("protect_feat_cli", "protect_feat_cli"))
    arms.append(("protect_feat_qem85", "protect_feat_qem85"))
    arms.append(("quad_flow", "quad_flow"))
    return arms


def parse_peak_kb(time_path: Path) -> int | None:
    try:
        txt = time_path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    m = _RSS_RE.search(txt)
    return int(m.group(1)) if m else None


def run_fym_bounded(
    cmd: list[str],
    time_file: Path,
    *,
    timeout_s: int = FYM_TIMEOUT_S,
    mem_bytes: int = FYM_MEM_BYTES,
) -> dict[str, Any]:
    time_file.parent.mkdir(parents=True, exist_ok=True)
    if time_file.exists():
        time_file.unlink()
    wrapped = [
        "timeout", "-s", "KILL", str(int(timeout_s)),
        "/usr/bin/time", "-v", "-o", str(time_file),
        "prlimit", f"--as={int(mem_bytes)}",
        *cmd,
    ]
    env = dict(os.environ)
    env["OMP_NUM_THREADS"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    t0 = time.monotonic()
    r = subprocess.run(wrapped, stdin=subprocess.DEVNULL, capture_output=True, text=True, env=env)
    wall = time.monotonic() - t0
    peak_kb = parse_peak_kb(time_file)
    rc = r.returncode
    if rc == 0:
        status = "ok"
    elif rc in (124, 137, -9) and wall >= timeout_s - 2.0:
        status = "timeout"
    elif rc in (137, -9):
        status = "oom_or_killed"
    elif rc == 101:
        status = "panic"
    else:
        status = "arm_error"
    return {
        "rc": rc,
        "status": status,
        "wall_s": round(wall, 2),
        "peak_kb": peak_kb,
        "stdout": r.stdout[-8000:],
        "stderr": r.stderr[-4000:],
        "cmd": cmd,
    }


def _find_saved_mesh(run_dir: Path) -> Path | None:
    rj = run_dir / "run.json"
    if rj.is_file():
        try:
            doc = json.loads(rj.read_text(encoding="utf-8"))
            for rel in doc.get("saved", []):
                p = run_dir / rel
                if p.is_file() and p.suffix.lower() in (".glb", ".obj", ".gltf"):
                    return p
                if p.is_dir():
                    lod0 = p / "lod0_v01.glb"
                    if lod0.is_file():
                        return lod0
        except Exception:
            pass
    for cand in (run_dir / "out.glb", run_dir / "quad" / "lod0_v01.glb"):
        if cand.is_file():
            return cand
    return None


# ---------------------------------------------------------------- Feature-based controls (2c)

def decompose_edges_to_curves(edges: list[tuple[int, int]]) -> list[tuple[list[int], bool]]:
    """Decompose undirected edge list into maximal non-branching open chains & closed cycles."""
    adj: dict[int, list[int]] = defaultdict(list)
    eset: set[tuple[int, int]] = set()
    for u, v in edges:
        if u == v:
            continue
        k = (u, v) if u < v else (v, u)
        if k not in eset:
            eset.add(k)
            adj[u].append(v)
            adj[v].append(u)
    for v in adj:
        adj[v].sort()

    visited: set[tuple[int, int]] = set()
    curves: list[tuple[list[int], bool]] = []
    junctions = sorted(v for v, nbs in adj.items() if len(nbs) != 2)
    jset = set(junctions)

    def ek(a: int, b: int) -> tuple[int, int]:
        return (a, b) if a < b else (b, a)

    for start in junctions:
        for nb in adj[start]:
            k = ek(start, nb)
            if k in visited:
                continue
            chain = [start, nb]
            visited.add(k)
            prev, cur = start, nb
            while cur not in jset:
                nbs = adj[cur]
                nxt = nbs[0] if nbs[1] == prev else nbs[1]
                k2 = ek(cur, nxt)
                if k2 in visited:
                    break
                visited.add(k2)
                chain.append(nxt)
                prev, cur = cur, nxt
                if cur == start:
                    break
            if len(chain) >= 3 and chain[0] == chain[-1]:
                mid = len(chain) // 2
                for sub in (chain[: mid + 1], chain[mid:]):
                    if len(sub) >= 2 and len(set(sub)) == len(sub):
                        curves.append((sub, False))
            elif len(chain) >= 2 and len(set(chain)) == len(chain):
                curves.append((chain, False))

    for v0 in sorted(adj.keys()):
        for nb in adj[v0]:
            k = ek(v0, nb)
            if k in visited:
                continue
            cyc = [v0]
            visited.add(k)
            prev, cur = v0, nb
            while cur != v0:
                cyc.append(cur)
                nbs = adj[cur]
                if len(nbs) != 2:
                    break
                nxt = nbs[0] if nbs[1] == prev else nbs[1]
                k2 = ek(cur, nxt)
                if k2 in visited:
                    if nxt == v0:
                        cur = v0
                    break
                visited.add(k2)
                prev, cur = cur, nxt
            if cur == v0 and len(cyc) >= 3 and len(set(cyc)) == len(cyc):
                curves.append((cyc, True))
            elif len(cyc) >= 2 and len(set(cyc)) == len(cyc):
                curves.append((cyc, False))
    return curves


def ensure_prop_features(root: Path, short: str, fym_bin: str) -> Path:
    fdir = root / "features" / short
    fdir.mkdir(parents=True, exist_ok=True)
    feat_json = fdir / "features_dihedral35.json"
    if feat_json.is_file():
        return feat_json
    cfg = EV.PROPS[short]
    res = run_fym_bounded(
        [fym_bin, "features", cfg["clean_high"], "--mode", "dihedral", "--angle", "35", "--weld", "-1", "--dump", str(feat_json)],
        fdir / "features.time",
    )
    (fdir / "features_meta.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    if res["rc"] != 0 or not feat_json.is_file():
        raise RuntimeError(f"features failed on {short}: {res['stderr']}")
    return feat_json


def build_feature_controls(
    V: np.ndarray,
    feat_edges: list[tuple[int, int]],
    budget: int,
    *,
    include_edge_cost: bool,
    max_json_bytes: int,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Build FYM-X2 controls JSON from `fymesher features` dihedral edges (file vertex ids)."""
    bb_lo = V.min(axis=0)
    bb_hi = V.max(axis=0)
    diag = float(np.linalg.norm(bb_hi - bb_lo))
    # Approximate target edge length at budget (surface area ~ 1.5 * diag^2 heuristic; chain min length = 0.04 * diag)
    min_chain_len = max(0.03 * diag, diag / max(math.sqrt(budget), 4.0) * 0.5)
    raw_curves = decompose_edges_to_curves(feat_edges)

    scored: list[tuple[float, list[int], bool]] = []
    for vs, closed in raw_curves:
        pts = V[vs]
        diffs = np.diff(pts, axis=0)
        clen = float(np.linalg.norm(diffs, axis=1).sum())
        if closed:
            clen += float(np.linalg.norm(pts[-1] - pts[0]))
        if clen >= min_chain_len:
            scored.append((clen, vs, closed))
    scored.sort(key=lambda x: (-x[0], -len(x[1]), x[1][0]))

    max_locks = max(8, int(round(0.04 * budget)))
    max_curve_verts = max(60, int(round(max_json_bytes / 18)))  # rough JSON bytes budget
    selected_curves: list[dict[str, Any]] = []
    used_edges: set[tuple[int, int]] = set()
    seen_verts: set[int] = set()
    locked_verts: set[int] = set()
    total_curve_verts = 0

    for clen, vs, closed in scored:
        if total_curve_verts + len(vs) > max_curve_verts:
            continue
        # Count new implicit locks (open endpoints + vertices shared across curves)
        new_locks = set()
        if not closed:
            if vs[0] not in locked_verts:
                new_locks.add(vs[0])
            if vs[-1] not in locked_verts:
                new_locks.add(vs[-1])
        for v in vs:
            if v in seen_verts and v not in locked_verts:
                new_locks.add(v)
        if len(locked_verts) + len(new_locks) > max_locks and selected_curves:
            continue
        selected_curves.append({"vertices": vs, "closed": closed, "corners": []})
        locked_verts.update(new_locks)
        seen_verts.update(vs)
        total_curve_verts += len(vs)
        n = len(vs)
        segs = n if closed else n - 1
        for i in range(segs):
            a, b = vs[i], vs[(i + 1) % n]
            used_edges.add((a, b) if a < b else (b, a))

    edge_cost: list[list[Any]] = []
    if include_edge_cost:
        rem = []
        for u, v in feat_edges:
            if u == v:
                continue
            k = (u, v) if u < v else (v, u)
            if k not in used_edges:
                rem.append(k)
        # Keep longest remaining feature edges up to budget cap
        if rem:
            arr = np.asarray(rem, dtype=np.int64)
            lens = np.linalg.norm(V[arr[:, 1]] - V[arr[:, 0]], axis=1)
            max_ec = min(len(rem), 250_000)
            if len(rem) > max_ec:
                idx = np.argpartition(-lens, max_ec)[:max_ec]
                arr = arr[idx]
            edge_cost = [[int(a), int(b), 10.0] for a, b in arr.tolist()]

    ctl: dict[str, Any] = {"version": 1, "ids": "file"}
    if selected_curves:
        ctl["protected_curves"] = selected_curves
        ctl["curve_tol"] = 0.005
    if edge_cost:
        ctl["edge_cost"] = edge_cost
    meta = {
        "n_feat_edges_in": len(feat_edges),
        "n_raw_curves": len(raw_curves),
        "n_curves": len(selected_curves),
        "n_curve_verts": total_curve_verts,
        "n_implied_locks": len(locked_verts),
        "n_edge_cost": len(edge_cost),
        "curve_tol": ctl.get("curve_tol"),
    }
    return ctl, meta


# ---------------------------------------------------------------- Run one (prop, arm, lod)

def run_one_arm_lod(
    root: Path,
    short: str,
    arm: str,
    slug: str,
    lod: int,
    fym_bin: str,
    feat_cache: dict[str, tuple[np.ndarray, list[tuple[int, int]]]],
) -> dict[str, Any]:
    cfg = EV.PROPS[short]
    budget = int(cfg["budgets"][lod])
    inp = Path(cfg["clean_high"])
    out_dir = root / "geo" / short / slug / f"L{lod}"
    meta_path = out_dir / "_meta.json"
    if meta_path.is_file():
        return json.loads(meta_path.read_text(encoding="utf-8"))
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp_base = Path(os.environ.get("TMPDIR", str(root / "_tmp"))) / "m7_work" / short / slug / f"L{lod}"
    if tmp_base.exists():
        shutil.rmtree(tmp_base)
    tmp_base.mkdir(parents=True, exist_ok=True)

    cand_dest = out_dir / "out.glb"
    extra_meta: dict[str, Any] = {}
    res: dict[str, Any]
    produced: Path | None = None

    try:
        if arm == "vc_ours":
            tmp_out = tmp_base / "out.glb"
            cmd = [fym_bin, "voxel", str(inp), "-o", str(tmp_out), "--faces", str(budget)]
            res = run_fym_bounded(cmd, out_dir / "arm.time")
            if res["rc"] == 0 and tmp_out.is_file():
                produced = tmp_out
        elif arm == "quad_flow":
            run_dir = tmp_base / "run_out"
            cmd = [
                fym_bin, "run", "builtin:remesh-quad", str(inp), "-o", str(run_dir),
                "--set", f"budget.tris={budget}", "--set", "quad.integer_solver=flow",
            ]
            res = run_fym_bounded(cmd, out_dir / "arm.time")
            if res["rc"] == 0:
                produced = _find_saved_mesh(run_dir)
                qobj = run_dir / "quad" / "lod0_quads_v01.obj"
                qrep = run_dir / "quad" / "quad_report.json"
                if qobj.is_file():
                    shutil.copyfile(qobj, out_dir / "quads.obj")
                if qrep.is_file():
                    shutil.copyfile(qrep, out_dir / "quad_report.json")
        elif arm == "protect_feat_cli":
            V, feat_edges = feat_cache[short]
            ctl, cmeta = build_feature_controls(V, feat_edges, budget, include_edge_cost=True, max_json_bytes=20_000_000)
            extra_meta["controls_meta"] = cmeta
            ctl_file = tmp_base / "controls.json"
            ctl_file.write_text(json.dumps(ctl), encoding="utf-8")
            extra_meta["controls_bytes"] = ctl_file.stat().st_size
            tmp_out = tmp_base / "out.glb"
            cmd = [
                fym_bin, "decimate", str(inp), "-o", str(tmp_out),
                "--target-faces", str(budget), "--crease-deg", "35", "--crease-weight", "100",
                "--controls", str(ctl_file),
            ]
            res = run_fym_bounded(cmd, out_dir / "arm.time")
            if res["rc"] == 0 and tmp_out.is_file():
                produced = tmp_out
        elif arm == "protect_feat_qem85":
            V, feat_edges = feat_cache[short]
            ctl, cmeta = build_feature_controls(V, feat_edges, budget, include_edge_cost=False, max_json_bytes=550_000)
            extra_meta["controls_meta"] = cmeta
            step_params: dict[str, Any] = {
                "target_faces": budget,
                "crease_deg": 35.0,
                "crease_weight": 20.0,
                "min_angle_deg": 0.0,
                "max_normal_turn_deg": 85.0,
            }
            if any(k in ctl for k in ("locked_vertices", "edge_cost", "protected_curves")):
                step_params["controls"] = ctl
            recipe = {
                "recipe": 1,
                "id": "m7-protect-feat-qem85",
                "doc": "M7 feature-controls protected decimation with 85-deg turn guard",
                "load": {"weld": {"mode": "exact"}},
                "steps": [
                    {"do": "run", "id": "dec", "module": "decimate.qem", "params": step_params},
                    {"do": "save", "id": "out", "path": "out.glb"},
                ],
            }
            rec_file = tmp_base / "recipe.json"
            rec_file.write_text(json.dumps(recipe), encoding="utf-8")
            extra_meta["recipe_bytes"] = rec_file.stat().st_size
            run_dir = tmp_base / "run_out"
            cmd = [fym_bin, "run", str(rec_file), str(inp), "-o", str(run_dir)]
            res = run_fym_bounded(cmd, out_dir / "arm.time")
            if res["rc"] == 0:
                produced = _find_saved_mesh(run_dir)
        elif arm.startswith("builtin:") or arm.startswith("recipe:"):
            recipe_arg = arm if arm.startswith("builtin:") else str(FY_ROOT / arm[len("recipe:"):])
            run_dir = tmp_base / "run_out"
            cmd = [
                fym_bin, "run", recipe_arg, str(inp), "-o", str(run_dir),
                "--set", f"budget.tris={budget}",
            ]
            res = run_fym_bounded(cmd, out_dir / "arm.time")
            if res["rc"] == 0:
                produced = _find_saved_mesh(run_dir)
                rj = run_dir / "run.json"
                if rj.is_file():
                    shutil.copyfile(rj, out_dir / "run.json")
        else:
            raise ValueError(f"unknown arm {arm}")

        tris_out = None
        mesh_sha = None
        if produced is not None and produced.is_file():
            shutil.copyfile(produced, cand_dest)
            V_o, F_o = glb_np.load(str(cand_dest))
            tris_out = int(len(F_o))
            h = hashlib.sha256()
            h.update(np.ascontiguousarray(V_o, np.float32).tobytes())
            h.update(np.ascontiguousarray(F_o, np.uint32).tobytes())
            mesh_sha = h.hexdigest()
        elif res["rc"] == 0:
            res["status"] = "no_mesh_output"

        doc = {
            "prop": cfg["id"],
            "short": short,
            "arm": arm,
            "slug": slug,
            "lod": lod,
            "budget": budget,
            "rc": res["rc"],
            "status": res["status"],
            "wall_s": res["wall_s"],
            "peak_kb": res["peak_kb"],
            "tris": tris_out,
            "at_budget": (tris_out is not None and tris_out > 0 and tris_out <= 1.02 * budget),
            "mesh_sha256": mesh_sha,
            "glb": str(cand_dest) if cand_dest.is_file() else None,
            "stderr_tail": res["stderr"][-400:] if res["rc"] != 0 else "",
            "cmd": res["cmd"],
            **extra_meta,
        }
        meta_path.write_text(json.dumps(doc, indent=1), encoding="utf-8")
        print(
            f"[geo] {short} L{lod} {slug}: status={doc['status']} tris={tris_out}/{budget} "
            f"wall={doc['wall_s']}s rss={round((doc['peak_kb'] or 0)/1024)}MB",
            flush=True,
        )
        return doc
    finally:
        shutil.rmtree(tmp_base, ignore_errors=True)


def run_one_router_lod(root: Path, short: str, k: int, lod: int, fym_bin: str, time_cap_s: int) -> dict[str, Any]:
    cfg = EV.PROPS[short]
    budget = int(cfg["budgets"][lod])
    slug = f"route_k{k}"
    out_dir = root / "geo" / short / slug / f"L{lod}"
    meta_path = out_dir / "_meta.json"
    if meta_path.is_file():
        return json.loads(meta_path.read_text(encoding="utf-8"))
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp_out = Path(os.environ.get("TMPDIR", str(root / "_tmp"))) / "m7_route" / f"k{k}" / f"{short}_L{lod}"
    if tmp_out.exists():
        shutil.rmtree(tmp_out)

    cmd = [
        PY_VENV, str(ROUTE_PY),
        "--in", cfg["clean_high"],
        "--budget", str(budget),
        "--out", str(tmp_out),
        "--k", str(k),
        "--tree", str(ROUTER_TREE),
        "--fymesher", fym_bin,
        "--time-cap-s", str(time_cap_s),
    ]
    env = dict(os.environ)
    env["OMP_NUM_THREADS"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    t0 = time.monotonic()
    r = subprocess.run(cmd, stdin=subprocess.DEVNULL, capture_output=True, text=True, env=env)
    wall = round(time.monotonic() - t0, 2)

    rj_src = tmp_out / "route.json"
    route_doc = None
    if rj_src.is_file():
        shutil.copyfile(rj_src, out_dir / "route.json")
        route_doc = json.loads(rj_src.read_text(encoding="utf-8"))

    cand_dest = out_dir / "out.glb"
    tris_out = None
    mesh_sha = None
    winner_arm = None
    if route_doc and route_doc.get("winner") and route_doc["winner"].get("mesh"):
        wmesh = Path(route_doc["winner"]["mesh"])
        winner_arm = route_doc["winner"].get("arm")
        if wmesh.is_file():
            shutil.copyfile(wmesh, cand_dest)
            V_o, F_o = glb_np.load(str(cand_dest))
            tris_out = int(len(F_o))
            h = hashlib.sha256()
            h.update(np.ascontiguousarray(V_o, np.float32).tobytes())
            h.update(np.ascontiguousarray(F_o, np.uint32).tobytes())
            mesh_sha = h.hexdigest()

    doc = {
        "prop": cfg["id"],
        "short": short,
        "arm": slug,
        "slug": slug,
        "lod": lod,
        "budget": budget,
        "rc": r.returncode,
        "status": (route_doc or {}).get("status", f"rc_{r.returncode}"),
        "winner_arm": winner_arm,
        "leaf_id": ((route_doc or {}).get("leaf") or {}).get("id"),
        "widening": (route_doc or {}).get("widening"),
        "wall_s": wall,
        "tris": tris_out,
        "at_budget": (tris_out is not None and tris_out > 0 and tris_out <= 1.02 * budget),
        "mesh_sha256": mesh_sha,
        "glb": str(cand_dest) if cand_dest.is_file() else None,
        "stderr_tail": r.stderr[-400:] if r.returncode not in (0, 3) else "",
        "cmd": cmd,
    }
    meta_path.write_text(json.dumps(doc, indent=1), encoding="utf-8")
    shutil.rmtree(tmp_out, ignore_errors=True)
    print(
        f"[route] {short} L{lod} k={k}: rc={r.returncode} status={doc['status']} "
        f"winner={winner_arm} tris={tris_out}/{budget} wall={wall}s",
        flush=True,
    )
    return doc


# ---------------------------------------------------------------- Subcommands

def selected_props(arg_prop: str | None) -> list[str]:
    if not arg_prop:
        return list(PROP_ORDER)
    out = [p.strip() for p in arg_prop.split(",") if p.strip()]
    for p in out:
        if p not in EV.PROPS:
            raise SystemExit(f"unknown prop {p}")
    return out


def cmd_geo(args: argparse.Namespace) -> None:
    root = Path(args.root)
    props = selected_props(args.prop)
    arms = all_non_router_arms()
    if args.arms:
        want = set(a.strip() for a in args.arms.split(","))
        arms = [(a, s) for a, s in arms if s in want or a in want]
        if not arms:
            raise SystemExit(f"no arms matched {args.arms}")

    need_feat = any(a in ("protect_feat_cli", "protect_feat_qem85") for a, _ in arms)
    feat_cache: dict[str, tuple[np.ndarray, list[tuple[int, int]]]] = {}
    if need_feat:
        for short in props:
            fj = ensure_prop_features(root, short, args.bin)
            V, _ = glb_np.load(EV.PROPS[short]["clean_high"])
            fdoc = json.loads(fj.read_text(encoding="utf-8"))
            feat_cache[short] = (V, [(int(u), int(v)) for u, v in fdoc["edges"]])
            print(f"[feat] {short}: {len(V)} verts, {len(fdoc['edges'])} dihedral35 edges", flush=True)

    jobs = []
    for short in props:
        for arm, slug in arms:
            for lod in (0, 1, 2):
                jobs.append((short, arm, slug, lod))

    workers = max(1, min(2, int(args.workers)))
    print(f"[geo] running {len(jobs)} jobs with workers={workers}", flush=True)
    if workers == 1:
        for short, arm, slug, lod in jobs:
            run_one_arm_lod(root, short, arm, slug, lod, args.bin, feat_cache)
    else:
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
            futs = [ex.submit(run_one_arm_lod, root, s, a, sl, l, args.bin, feat_cache) for s, a, sl, l in jobs]
            for f in concurrent.futures.as_completed(futs):
                f.result()


def cmd_route(args: argparse.Namespace) -> None:
    root = Path(args.root)
    props = selected_props(args.prop)
    ks = [int(x) for x in args.ks.split(",")]
    jobs = [(short, k, lod) for short in props for k in ks for lod in (0, 1, 2)]
    workers = max(1, min(2, int(args.workers)))
    print(f"[route] running {len(jobs)} jobs with workers={workers}, time_cap_s={args.time_cap_s}", flush=True)
    if workers == 1:
        for short, k, lod in jobs:
            run_one_router_lod(root, short, k, lod, args.bin, args.time_cap_s)
    else:
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
            futs = [ex.submit(run_one_router_lod, root, s, k, l, args.bin, args.time_cap_s) for s, k, l in jobs]
            for f in concurrent.futures.as_completed(futs):
                f.result()


def discover_m7_items(root: Path, short: str) -> tuple[list[dict[str, Any]], dict[str, str]]:
    """Discover all produced M7 meshes for `short` and build SHA-256 deduplication map (key -> canonical_key)."""
    gdir = root / "geo" / short
    items: list[dict[str, Any]] = []
    if not gdir.is_dir():
        return items, {}
    for slug_dir in sorted(gdir.iterdir()):
        if not slug_dir.is_dir():
            continue
        slug = slug_dir.name
        for lod in (0, 1, 2):
            mp = slug_dir / f"L{lod}" / "_meta.json"
            if not mp.is_file():
                continue
            m = json.loads(mp.read_text(encoding="utf-8"))
            if not m.get("glb") or not os.path.isfile(m["glb"]) or not m.get("tris"):
                continue
            key = f"m7_{slug}_L{lod}"
            items.append({
                "key": key,
                "slug": slug,
                "arm": m["arm"],
                "lod": lod,
                "budget": m["budget"],
                "tris": m["tris"],
                "at_budget": m["at_budget"],
                "mesh_sha256": m["mesh_sha256"],
                "high_glb": m["glb"],
                "bench_glb": str(root / "bench_glb" / short / f"{key}.glb"),
                "zup_npz": str(root / "bake_in" / short / f"{key}.npz"),
            })
    # Deduplicate by (lod, mesh_sha256) so identical meshes (e.g. router picking a pool arm) aren't scored/baked twice
    seen_hash: dict[tuple[int, str], str] = {}
    canon_map: dict[str, str] = {}
    for it in items:
        hk = (it["lod"], it["mesh_sha256"])
        if hk not in seen_hash:
            seen_hash[hk] = it["key"]
        canon_map[it["key"]] = seen_hash[hk]
    return items, canon_map



def merge_canon_map(existing: dict[str, str], items: list[dict[str, Any]]) -> tuple[dict[str, str], list[str]]:
    """Extend an existing canon map with newly produced items WITHOUT re-keying old entries.

    A new item whose (lod, mesh_sha256) equals an already-canonical mesh maps to that key (so it reuses the
    stored game score / gate / bake); otherwise it becomes its own canonical key and is returned in `unscored_new`.
    """
    out = dict(existing)
    by_hash: dict[tuple[int, str], str] = {}
    for it in items:
        ck = existing.get(it["key"])
        if ck is not None and ck == it["key"]:
            by_hash.setdefault((it["lod"], it["mesh_sha256"]), ck)
    unscored_new: list[str] = []
    for it in items:
        if it["key"] in out:
            continue
        hk = (it["lod"], it["mesh_sha256"])
        if hk in by_hash:
            out[it["key"]] = by_hash[hk]
        else:
            out[it["key"]] = it["key"]
            by_hash[hk] = it["key"]
            unscored_new.append(it["key"])
    return out, unscored_new


def load_canon_map(root: Path, short: str) -> tuple[list[dict[str, Any]], dict[str, str]]:
    """Items + canon map; when a stored _canon_map.json exists it is EXTENDED (merge_canon_map), never re-keyed, so
    stored scores / bakes stay addressable (FYM-M7c: new arms added after the first scoring pass)."""
    items, fresh = discover_m7_items(root, short)
    cpath = root / "geo" / short / "_canon_map.json"
    if not cpath.is_file():
        return items, fresh
    merged, _ = merge_canon_map(json.loads(cpath.read_text(encoding="utf-8")), items)
    return items, merged


def cmd_dedup(args: argparse.Namespace) -> None:
    """Hash-only dedup of new meshes against the existing canon map (no game tools needed)."""
    root = Path(args.root)
    for short in selected_props(args.prop):
        items, _ = discover_m7_items(root, short)
        cpath = root / "geo" / short / "_canon_map.json"
        existing = json.loads(cpath.read_text(encoding="utf-8")) if cpath.is_file() else {}
        merged, unscored_new = merge_canon_map(existing, items)
        added = sorted(set(merged) - set(existing))
        for k in added:
            print(f"[dedup] {short} {k} -> {merged[k]}" + ("  (NEW, unscored)" if k in unscored_new else "  (reuses stored score)"), flush=True)
        if added and not args.dry_run:
            cpath.write_text(json.dumps(merged, indent=1), encoding="utf-8")


def cmd_prep_eval(args: argparse.Namespace) -> None:
    """Build bench-frame Y-up GLBs, Z-up NPZs, dedup maps, and run game prim.py gate on all canonical meshes."""
    root = Path(args.root)
    for short in selected_props(args.prop):
        cfg = EV.PROPS[short]
        frame, _ = EV.frame_of(cfg)
        items, canon_map = load_canon_map(root, short)
        (root / "bench_glb" / short).mkdir(parents=True, exist_ok=True)
        (root / "bake_in" / short).mkdir(parents=True, exist_ok=True)
        (root / "gate" / short).mkdir(parents=True, exist_ok=True)
        (root / "geo" / short / "_canon_map.json").write_text(json.dumps(canon_map, indent=1), encoding="utf-8")

        canon_items = [it for it in items if canon_map[it["key"]] == it["key"]]
        print(f"[prep] {short}: {len(items)} produced items -> {len(canon_items)} unique meshes", flush=True)
        for it in canon_items:
            if not os.path.isfile(it["bench_glb"]) or not os.path.isfile(it["zup_npz"]):
                V2, F = EV.high_glb_to_bench_yup(it["high_glb"], frame)
                if not os.path.isfile(it["bench_glb"]):
                    glb_np.save(it["bench_glb"], V2, F)
                if not os.path.isfile(it["zup_npz"]):
                    Vz = EV.yup_to_zup(V2)
                    np.savez(it["zup_npz"], V=Vz.astype(np.float64), F=F.astype(np.int32))
            kdir = root / "gate" / short / ("kgate_" + it["key"])
            if not (kdir / "gate.json").is_file():
                if kdir.exists():
                    shutil.rmtree(kdir)
                r = subprocess.run(
                    [EV.KP, "-B", "-I", EV.PRIM_PY, "gate", "--mesh", it["high_glb"], "--out", str(kdir)],
                    stdin=subprocess.DEVNULL, capture_output=True, text=True,
                )
                (root / "gate" / short / f"kgate_{it['key']}.log").write_text(r.stdout + "\n" + r.stderr, encoding="utf-8")
        print(f"[prep] {short}: bench_glb + zup_npz + prim.py gate done ({len(canon_items)} unique)", flush=True)


def cmd_score(args: argparse.Namespace) -> None:
    """Run the project's fixed score_sharp_v01.py in place (resumable batches) on canonical meshes."""
    root = Path(args.root)
    env = dict(os.environ)
    env["OMP_NUM_THREADS"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    named_always = {
        "route_k3", "route_k5", "route_k3_main", "route_k3_main_bf", "builtin_game_multipart", "protect_feat_cli", "protect_feat_qem85",
        "quad_flow", "builtin_decimate_vis", "game_vis_qem_mild", "game_vis_qem_balanced", "game_vis_qem_strong",
    }

    for short in selected_props(args.prop):
        cfg = EV.PROPS[short]
        items, canon_map = load_canon_map(root, short)
        # Map canonical key -> whether any arm using it is eligible or named
        canon_keep: set[str] = set()
        for it in items:
            ck = canon_map[it["key"]]
            if args.all_items or it["at_budget"] or it["slug"] in named_always:
                canon_keep.add(ck)
        canon_items = [it for it in items if it["key"] in canon_keep and canon_map[it["key"]] == it["key"]]

        sdir = root / "score" / short
        sdir.mkdir(parents=True, exist_ok=True)
        merged_path = sdir / "score_merged.json"
        merged: dict[str, Any] = {}
        if merged_path.is_file():
            merged = json.loads(merged_path.read_text(encoding="utf-8")).get("items", {})
        # Also pull any completed batch files
        for bp in sorted(sdir.glob("batch_*.json")):
            try:
                merged.update(json.loads(bp.read_text(encoding="utf-8")).get("items", {}))
            except Exception:
                pass

        todo = [it for it in canon_items if it["key"] not in merged]
        print(f"[score] {short}: {len(canon_items)} target unique items, {len(merged)} cached, {len(todo)} todo", flush=True)

        batch_sz = max(1, int(args.batch_size))
        b_idx = len(list(sdir.glob("batch_*.json")))
        img_dir = sdir / "imgs"
        img_dir.mkdir(parents=True, exist_ok=True)

        for i in range(0, len(todo), batch_sz):
            chunk = todo[i : i + batch_sz]
            b_idx += 1
            out_json = sdir / f"batch_{b_idx:03d}.json"
            while out_json.exists():
                b_idx += 1
                out_json = sdir / f"batch_{b_idx:03d}.json"
            args_items = [f"{it['key']}={it['bench_glb']}" for it in chunk]
            py_snippet = (
                "import sys, runpy; sys.path.insert(0, %r); sys.dont_write_bytecode = True; "
                "import sharp_common_v01 as SC; SC.BENCH = %r; "
                "sys.argv = ['score_sharp_v01.py', %r, %r, %r, %r] + %r; "
                "runpy.run_path(%r, run_name='__main__')"
            ) % (
                EV.SCORE_FIX_DIR,
                cfg["bench_root"],
                cfg["id"],
                cfg["s1_cache"],
                str(out_json),
                str(img_dir),
                args_items,
                os.path.join(EV.SCORE_FIX_DIR, "score_sharp_v01.py"),
            )
            t0 = time.monotonic()
            log_p = sdir / f"batch_{b_idx:03d}.log"
            if args.skip_a2:
                cmd_sc = [
                    EV.KP, "-B", "-I", str(FY_ROOT / "tools" / "m7_score_game_props_v01.py"),
                    EV.SCORE_FIX_DIR, cfg["bench_root"], cfg["id"], cfg["s1_cache"],
                    str(out_json), str(img_dir), *args_items,
                ]
            else:
                cmd_sc = [EV.KP, "-B", "-I", "-c", py_snippet]
            with open(log_p, "w", encoding="utf-8") as lf:
                r = subprocess.run(cmd_sc, stdin=subprocess.DEVNULL, stdout=lf, stderr=subprocess.STDOUT, env=env)
            dt = round(time.monotonic() - t0, 1)
            print(f"[score] {short} batch {b_idx} ({len(chunk)} items): rc={r.returncode} in {dt}s", flush=True)
            if r.returncode != 0 or not out_json.is_file():
                raise RuntimeError(f"score batch failed on {short}: see {log_p}")
            merged.update(json.loads(out_json.read_text(encoding="utf-8")).get("items", {}))
            merged_path.write_text(json.dumps({"prop": cfg["id"], "items": merged}, indent=1), encoding="utf-8")

        merged_path.write_text(json.dumps({"prop": cfg["id"], "items": merged}, indent=1), encoding="utf-8")


def cmd_bake_measure(args: argparse.Namespace) -> None:
    """Run game xatlas_uv_v03 -> Blender bl_sharp_remesh --mode bake -> bl_render_atlas via orch-res blender."""
    root = Path(args.root)
    sys.path.insert(0, EV.TOOLS_ASSET_BENCH)
    import contract as C  # noqa: E402

    VIEWS = [[a, 15] for a in range(0, 360, 45)] + [[a, 45] for a in (0, 90, 180, 270)]
    RING, ELEVATED, WIRE_VIEWS = list(range(8)), [8, 9, 10, 11], [0, 2, 4, 6]
    named_always = {
        "route_k3", "route_k5", "route_k3_main", "route_k3_main_bf", "builtin_game_multipart", "protect_feat_cli", "protect_feat_qem85",
        "quad_flow", "builtin_decimate_vis", "game_vis_qem_mild", "game_vis_qem_balanced", "game_vis_qem_strong",
    }

    for short in selected_props(args.prop):
        cfg = EV.PROPS[short]
        items, canon_map = load_canon_map(root, short)
        canon_keep: set[str] = set()
        for it in items:
            ck = canon_map[it["key"]]
            if args.all_items or it["at_budget"] or it["slug"] in named_always:
                canon_keep.add(ck)
        canon_items = [it for it in items if it["key"] in canon_keep and canon_map[it["key"]] == it["key"]]

        in_dir = root / "bake_in" / short
        uv_dir = root / "uv_xatlas" / short
        bake_out = root / "bake_out" / short
        mdir = root / "measure" / short
        for d in (in_dir, uv_dir, bake_out, mdir):
            d.mkdir(parents=True, exist_ok=True)

        # Step 1: UV unwrap with xatlas (with dedup pre-check if mesh has duplicate/degenerate faces)
        uv_records: dict[str, dict[str, Any]] = {}
        uv_log_path = in_dir / "uv_log_m7.json"
        if uv_log_path.is_file():
            uv_records = json.loads(uv_log_path.read_text(encoding="utf-8"))

        todo_bake: list[dict[str, Any]] = []
        for it in canon_items:
            key = it["key"]
            L = it["lod"]
            px = EV.LOD_TEX_PX[L]
            if (bake_out / f"{key}.glb").is_file() and (bake_out / f"{key}_record.json").is_file():
                continue

            raw_npz = Path(it["zup_npz"])
            # Check for duplicate/degenerate faces (exact M6 retry-v02 rule so Blender validate() never crashes)
            with np.load(raw_npz) as z:
                V0, F0 = z["V"].astype(np.float64), z["F"].astype(np.int32)
            Vc, Fc = EV.clean_dup_faces(V0, F0)
            dedup_dropped = int(len(F0) - len(Fc))
            use_npz = raw_npz
            if dedup_dropped > 0:
                use_npz = in_dir / f"{key}_dedup.npz"
                if not use_npz.is_file():
                    np.savez(use_npz, V=Vc, F=Fc)

            uv_packed = in_dir / f"{key}_uv.npz"
            xdir = uv_dir / key
            uv_mode = "smart"
            uv_note = f"dedup={dedup_dropped}" if dedup_dropped else ""
            if uv_packed.is_file():
                uv_mode = "npz"
            else:
                if not xdir.exists():
                    try:
                        r = subprocess.run(
                            ["python3", "-B", "-I", EV.XATLAS_TOOL, str(use_npz), str(xdir), "--tex", str(px)],
                            stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=120,
                        )
                        rc = r.returncode
                        last = (r.stdout + "\n" + r.stderr).strip().splitlines()[-1:] or [""]
                        uv_note = (uv_note + " " + f"rc={rc} {last[0][:100]}").strip()
                    except subprocess.TimeoutExpired:
                        rc = 124
                        uv_note = (uv_note + " xatlas timeout 120s -> smart").strip()
                else:
                    rc = 0 if (xdir / "uv.npz").is_file() else 2
                uv_file = xdir / "uv.npz"
                if rc == 0 and uv_file.is_file():
                    with np.load(uv_file) as zu:
                        cuv = zu["corner_uv"].astype(np.float32)
                    uj = xdir / "uv.json"
                    meta: dict[str, Any] = {"uv": json.loads(uj.read_text(encoding="utf-8")) if uj.is_file() else {"method": "xatlas_v03"}}
                    if dedup_dropped:
                        meta["dedup_faces"] = [int(len(F0)), int(len(Fc))]
                    np.savez(uv_packed, V=Vc, F=Fc, corner_uv=cuv, meta=json.dumps(meta))
                    uv_mode = "npz"

            uv_records[key] = {"key": key, "lod": L, "px": px, "uv_mode": uv_mode, "dedup_dropped": dedup_dropped, "note": uv_note}
            todo_bake.append({
                "label": key,
                "npz": str(uv_packed if uv_mode == "npz" else use_npz),
                "uv": uv_mode,
                "px": px,
                "out_dir": str(bake_out),
                "stem": key,
                "asset_name": cfg["id"],
            })
        uv_log_path.write_text(json.dumps(uv_records, indent=1), encoding="utf-8")

        # Step 2: Bake in batches of <= 25 items via orch-res run blender -- timeout -s KILL 900
        bake_batch = max(1, int(args.bake_batch))
        b_idx = len(list(bake_out.glob("summary_b*.json")))
        bakeref_glb = os.path.join(cfg["bench_root"], cfg["id"], "bakeref_v01.glb")
        for i in range(0, len(todo_bake), bake_batch):
            chunk = todo_bake[i : i + bake_batch]
            b_idx += 1
            summ = bake_out / f"summary_b{b_idx:03d}.json"
            while summ.exists():
                b_idx += 1
                summ = bake_out / f"summary_b{b_idx:03d}.json"
            job_path = in_dir / f"bake_job_b{b_idx:03d}.json"
            job_doc = {
                "schema": "sharp_remesh/bake_v01",
                "mode": "bake",
                "asset_id": cfg["id"],
                "tools_dir": EV.TOOLS_ASSET_BENCH,
                "bakeref_glb": bakeref_glb,
                "cage_rel": 0.02,
                "bake_samples": 4,
                "bake_ray_rel": 0.06,
                "threads": None,
                "summary_out": str(summ),
                "items": chunk,
            }
            job_path.write_text(json.dumps(job_doc, indent=1), encoding="utf-8")
            log_path = bake_out / f"bake_b{b_idx:03d}.log"
            cmd = [
                ORCH_RES, "run", "blender", "--",
                "timeout", "-s", "KILL", str(BLENDER_TIMEOUT_S),
                BLENDER, "-b", "--factory-startup", "--python-exit-code", "1",
                "-P", EV.BL_SHARP_REMESH, "--", "--mode", "bake", "--job", str(job_path),
            ]
            t0 = time.monotonic()
            with open(log_path, "w", encoding="utf-8") as lf:
                r = subprocess.run(cmd, stdin=subprocess.DEVNULL, stdout=lf, stderr=subprocess.STDOUT)
            print(f"[bake] {short} b{b_idx} ({len(chunk)} items): rc={r.returncode} in {time.monotonic()-t0:.1f}s", flush=True)
            if not summ.is_file():
                raise RuntimeError(f"bake batch failed on {short}: see {log_path}")

        # Step 3: Measure colour MAD via bl_render_atlas.py (each canonical item measured as single-LOD variant at its LOD)
        # Note: bl_render_atlas.py writes lods[idx] with lod=idx (0, 1, 2). So we group canonical items by LOD=0/1/2
        # into 3-slot packs (or exact-LOD variants) so `lod` index in measure JSON matches the item's true LOD!
        # Even simpler and exact: pass 1 variant per canonical item? Wait: bl_render_atlas.py indexes `lods` as 0..len-1
        # and uses `lod` index only for labeling & tex_px check; colour_mad_ratio is computed identically per mesh!
        # Let's verify: group by slug (all baked canonical items for that slug) or pack per-item with exact lod label.
        # To keep atlas renders exact for sheets too, group baked items by `key` as a 1-LOD variant (each gets its own
        # `<key>_atlas.jpg` and `<key>_measure.json`), OR group by slug when all 3 LODs are canonical.
        # Grouping each canonical `key` as variant_id=key with lods=[bake_out/<key>.glb] gives exact 1:1 colour_mad_ratio
        # AND an exact LOD-specific atlas image `<key>_atlas.jpg` for every single prop x arm x LOD!
        todo_meas = []
        for it in canon_items:
            key = it["key"]
            glb = bake_out / f"{key}.glb"
            mj = mdir / f"{key}_measure.json"
            if glb.is_file() and not mj.is_file():
                todo_meas.append({
                    "variant_id": key,
                    "lods": [str(glb)],
                    "quads": [None],
                    "atlas": str(mdir / f"{key}_atlas.jpg"),
                    "measure": str(mj),
                    "montage_dir": None,
                })

        cache_dir = os.path.join(cfg["bench_root"], cfg["id"])
        pkey = json.loads(Path(cache_dir, "prep_key_v01.json").read_text(encoding="utf-8"))
        meas_batch = max(1, int(args.meas_batch))
        m_idx = len(list(mdir.glob("render_job_b*.json")))
        for i in range(0, len(todo_meas), meas_batch):
            chunk = todo_meas[i : i + meas_batch]
            m_idx += 1
            rjob_p = mdir / f"render_job_b{m_idx:03d}.json"
            while rjob_p.exists():
                m_idx += 1
                rjob_p = mdir / f"render_job_b{m_idx:03d}.json"
            rjob = {
                "asset_class": cfg["render_class"],
                "ref_npz": os.path.join(cache_dir, "ref_v01.npz"),
                "views_npz": os.path.join(cache_dir, "views_v01.npz"),
                "proxy_glb": os.path.join(cache_dir, "proxy_v01.glb"),
                "views": VIEWS,
                "ring": RING,
                "elevated": ELEVATED,
                "wire_views": WIRE_VIEWS,
                "ref_info": {
                    "ref_kind": pkey.get("ref_kind", "high"),
                    "ref_sha256": pkey.get("ref_sha256"),
                    "proxy_sha256": pkey.get("proxy_sha256"),
                    "prep_tag": pkey.get("tag", "v01"),
                },
                "montages": None,
                "ref_montage_dir": None,
                "mask_px": 512,
                "cell_px": C.ATLAS_LAYOUT_V01["cell_px"],
                "tag": "m7_v01",
                "layout": {"w": C.ATLAS_LAYOUT_V01["w"], "h": C.ATLAS_LAYOUT_V01["h"], "cells": C.ATLAS_LAYOUT_V01["cells"]},
                "variants": chunk,
            }
            rjob_p.write_text(json.dumps(rjob, indent=1), encoding="utf-8")
            rlog = mdir / f"render_b{m_idx:03d}.log"
            cmd = [
                ORCH_RES, "run", "blender", "--",
                "timeout", "-s", "KILL", str(BLENDER_TIMEOUT_S),
                BLENDER, "-b", "--factory-startup", "--python-exit-code", "1",
                "-P", EV.BL_RENDER_ATLAS, "--", str(rjob_p),
            ]
            t0 = time.monotonic()
            with open(rlog, "w", encoding="utf-8") as lf:
                r = subprocess.run(cmd, stdin=subprocess.DEVNULL, stdout=lf, stderr=subprocess.STDOUT)
            print(f"[measure] {short} b{m_idx} ({len(chunk)} variants): rc={r.returncode} in {time.monotonic()-t0:.1f}s", flush=True)
            if r.returncode != 0:
                raise RuntimeError(f"measure batch failed on {short}: see {rlog}")


def main() -> None:
    p = argparse.ArgumentParser(description="FYM-M7 game 5-prop re-benchmark runner")
    sub = p.add_subparsers(dest="cmd", required=True)

    sg = sub.add_parser("geo")
    sg.add_argument("--root", required=True)
    sg.add_argument("--bin", required=True)
    sg.add_argument("--prop", default=None)
    sg.add_argument("--arms", default=None)
    sg.add_argument("--workers", type=int, default=2)

    sr = sub.add_parser("route")
    sr.add_argument("--root", required=True)
    sr.add_argument("--bin", required=True)
    sr.add_argument("--prop", default=None)
    sr.add_argument("--ks", default="3,5")
    sr.add_argument("--workers", type=int, default=2)
    sr.add_argument("--time-cap-s", type=int, default=ROUTE_TIME_CAP_S)

    sp = sub.add_parser("prep-eval")
    sp.add_argument("--root", required=True)
    sp.add_argument("--prop", default=None)

    ss = sub.add_parser("score")
    ss.add_argument("--root", required=True)
    ss.add_argument("--prop", default=None)
    ss.add_argument("--batch-size", type=int, default=12)
    ss.add_argument("--all-items", action="store_true")
    ss.add_argument("--skip-a2", action="store_true", help="Omit non-gated a2 brute-force normal loop (0.0000 delta on all gate metrics)")

    sb = sub.add_parser("bake-measure")
    sb.add_argument("--root", required=True)
    sb.add_argument("--prop", default=None)
    sb.add_argument("--bake-batch", type=int, default=25)
    sb.add_argument("--meas-batch", type=int, default=25)
    sb.add_argument("--all-items", action="store_true")

    sd = sub.add_parser("dedup", help="extend _canon_map.json by mesh hash only (no game tools)")
    sd.add_argument("--root", required=True)
    sd.add_argument("--prop", default=None)
    sd.add_argument("--dry-run", action="store_true")

    args = p.parse_args()
    {
        "dedup": cmd_dedup,
        "geo": cmd_geo,
        "route": cmd_route,
        "prep-eval": cmd_prep_eval,
        "score": cmd_score,
        "bake-measure": cmd_bake_measure,
    }[args.cmd](args)


if __name__ == "__main__":
    main()
