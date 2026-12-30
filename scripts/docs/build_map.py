#!/usr/bin/env python3
"""Generate docs/map/map_data.json and self-contained docs/map/fymesher_map.html.

Collects live facts from the fymesher CLI (`fymesher modules --json`, `fymesher recipes --json`),
repo recipe files (`recipes/**/*.json`), and decision trees (`recipes/tree/*.json`), merges them
with hand-curated architecture/plan annotations (`docs/map/map_curated.json`), and emits a single
deterministic, offline, zero-network interactive SVG HTML file (< 1.5 MB).

Standard library only.
"""
from __future__ import annotations

import argparse
import html
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[2]
DEFAULT_CURATED = REPO / "docs/map/map_curated.json"
DEFAULT_DATA_OUT = REPO / "docs/map/map_data.json"
DEFAULT_HTML_OUT = REPO / "docs/map/fymesher_map.html"

FORBIDDEN_PRIVACY_PATTERNS = (
    re.compile(r"private/", re.IGNORECASE),
    re.compile(r"/run/media/", re.IGNORECASE),
    re.compile(r"/home/", re.IGNORECASE),
    re.compile(r"\billbeback\b", re.IGNORECASE),
)
URL_RE = re.compile(r"https?://\S+", re.IGNORECASE)

# Layer 4 "MODULES + RECIPES" band that the module columns share (grp_modules_all is y=914 h=346; the
# header takes its first 34 px, the band keeps a small margin at the bottom).
MODULE_BAND_TOP = 976
MODULE_BAND_BOTTOM = 1260
MODULE_ROW_H_MAX = 38   # the original box height while the rows fit
# Legibility floor; a taller stack than this needs a taller region, not smaller boxes. 26, not 20 (FYM-D9P P3-4):
# the compact title (11.4 px DejaVu Sans Mono 600) sits on baseline y+h-15 and its tallest glyphs rise 9.4 px
# above it (headless-Chrome canvas measureText, 20x scale), so the ink top is y+h-24.4 and needs h >= 25.4.
MODULE_ROW_H_MIN = 26
MODULE_GAP_MIN = 3


def fit_rows(n_rows: int, top: int, bottom: int, h_max: int = MODULE_ROW_H_MAX, h_min: int = MODULE_ROW_H_MIN) -> tuple[int, int]:
    """Box height and gap for a stack of `n_rows` equal rows inside [top, bottom], derived from the count.

    Rows keep (h_max, gap 8 px) while they fit; past that the gap drops to MODULE_GAP_MIN (3 px) and the box is
    the largest height that fits, never above h_max (a short band with few rows keeps h_max, not a taller box)
    and never below h_min. Same inputs -> same output, so the generated map stays deterministic. The caller owns
    the case where even h_min does not fit.
    """
    if n_rows <= 0:
        return h_max, 8
    avail = bottom - top
    h, gap = h_max, 8
    if (h + gap) * n_rows - gap <= avail:
        return h, gap
    gap = MODULE_GAP_MIN
    h = (avail + gap) // n_rows - gap
    return max(h_min, min(h_max, h)), gap


def sanitize_path(p: str | None) -> str | None:
    """Normalize host-specific absolute repo paths to repo-relative strings; drop private paths."""
    if p is None:
        return None
    s = str(p).strip()
    if not s:
        return None
    # Normalize any absolute checkout prefix to repo-relative
    s = re.sub(r"^/home/[^/]+/fymesher(?:-orch-wt/[^/]+)?/", "", s)
    if any(pat.search(s) for pat in FORBIDDEN_PRIVACY_PATTERNS):
        return None
    return s


def strip_urls(obj: Any) -> Any:
    """Recursively strip http(s) URLs and normalize repo paths so emitted JSON/HTML stay 100% offline."""
    if isinstance(obj, dict):
        out: dict[str, Any] = {}
        for k, v in obj.items():
            if k == "url":
                continue
            if k in ("sheet_path", "evidence_root", "results_csv", "results_json", "sheets_dir", "manifest"):
                out[k] = sanitize_path(v) if isinstance(v, str) else strip_urls(v)
            elif k == "sheets" and isinstance(v, list):
                out[k] = [x for x in (sanitize_path(item) for item in v) if x]
            else:
                out[k] = strip_urls(v)
        return out
    if isinstance(obj, list):
        return [strip_urls(x) for x in obj]
    if isinstance(obj, str):
        s = re.sub(r"/home/[^/]+/fymesher(?:-orch-wt/[^/]+)?/", "", obj)
        s = URL_RE.sub("", s).strip()
        return s
    return obj


def detect_main_sha(repo: Path, override: str | None = None) -> str:
    """Deterministic short SHA of `main` (or merge-base with HEAD) for 'generated from main <sha>'."""
    if override:
        return override.strip()
    for cmd in (
        ["git", "merge-base", "HEAD", "main"],
        ["git", "rev-parse", "main"],
        ["git", "rev-parse", "HEAD"],
    ):
        try:
            r = subprocess.run(cmd, cwd=repo, capture_output=True, text=True, check=False)
            if r.returncode == 0 and r.stdout.strip():
                sha = r.stdout.strip()
                r2 = subprocess.run(["git", "rev-parse", "--short", sha], cwd=repo, capture_output=True, text=True, check=False)
                return r2.stdout.strip() if r2.returncode == 0 and r2.stdout.strip() else sha[:7]
        except OSError:
            pass
    return "unknown"


def resolve_cli_bin(cli_arg: str | None, repo: Path) -> str | None:
    """Locate a fymesher binary from --cli-bin, $FYMESHER_BIN, or local target dirs."""
    candidates: list[Path] = []
    if cli_arg:
        candidates.append(Path(cli_arg))
    env_bin = os.environ.get("FYMESHER_BIN")
    if env_bin:
        candidates.append(Path(env_bin))
    for rel in ("target/release/fymesher", "target/debug/fymesher"):
        candidates.append(repo / rel)
    for c in candidates:
        if c.is_file() and os.access(c, os.X_OK):
            return str(c)
    return None


def load_cli_facts(
    repo: Path,
    cli_bin: str | None,
    modules_json: Path | None,
    recipes_json: Path | None,
) -> tuple[dict[str, Any], dict[str, Any], str]:
    """Collect `modules --json` and `recipes --json` from CLI, explicit JSONs, or static repo fallback."""
    if modules_json and recipes_json:
        return (
            json.loads(modules_json.read_text(encoding="utf-8")),
            json.loads(recipes_json.read_text(encoding="utf-8")),
            "json-files",
        )
    if cli_bin:
        m_proc = subprocess.run([cli_bin, "modules", "--json"], cwd=repo, capture_output=True, text=True, check=True)
        r_proc = subprocess.run([cli_bin, "recipes", "--json"], cwd=repo, capture_output=True, text=True, check=True)
        return json.loads(m_proc.stdout), json.loads(r_proc.stdout), "cli-live"

    # Fallback: read existing map_data.json cli_facts if present, else synthesize from crates/fymesher-core
    existing = repo / "docs/map/map_data.json"
    if existing.is_file():
        old = json.loads(existing.read_text(encoding="utf-8"))
        if "cli_modules_raw" in old and "cli_recipes_raw" in old:
            print("build_map: no CLI binary provided; reusing committed CLI facts from docs/map/map_data.json", file=sys.stderr)
            return old["cli_modules_raw"], old["cli_recipes_raw"], "committed-snapshot"

    # Last-resort static parse from crates/fymesher-core/recipes/*.json
    print("build_map: warning: no CLI binary found; using static fallback parser", file=sys.stderr)
    recipes = []
    for p in sorted((repo / "crates/fymesher-core/recipes").glob("*.json")):
        d = json.loads(p.read_text(encoding="utf-8"))
        recipes.append({
            "id": d["id"],
            "uri": f"builtin:{d['id']}",
            "alias": None,
            "doc": d.get("doc", ""),
            "budget": d.get("budget"),
            "load": d.get("load", {}),
            "steps": d.get("steps", []),
        })
    mod_ids = sorted({
        s["module"]
        for r in recipes
        for s in r.get("steps", [])
        if s.get("do") == "run" and s.get("module")
    })
    mods = [{"id": mid, "kind": "Transform", "summary": "", "inputs": [], "provides": [], "classes": ["any"], "params": []} for mid in mod_ids]
    return (
        {"count": len(mods), "modules": mods, "loaders": [{"id": "obj", "extensions": ["obj"]}, {"id": "gltf", "extensions": ["glb", "gltf"]}, {"id": "ply", "extensions": ["ply"]}], "writers": []},
        {"count": len(recipes), "recipes": recipes},
        "static-fallback",
    )


def parse_tree_file(path: Path, repo: Path) -> dict[str, Any]:
    """Parse either nested (`root` dict) or flat (`nodes` list) recipes/tree/*.json into a normalized tree."""
    raw = strip_urls(json.loads(path.read_text(encoding="utf-8")))
    tree_id = path.stem.replace("_tree", "")
    nodes: list[dict[str, Any]] = []
    edges: list[dict[str, Any]] = []
    leaves: list[dict[str, Any]] = []

    def format_evidence(ev: Any) -> str:
        if ev is None:
            return ""
        if isinstance(ev, str):
            return ev
        if isinstance(ev, dict):
            for k in ("metrics_vs_baseline", "note"):
                if isinstance(ev.get(k), str) and ev[k].strip():
                    return ev[k].strip()
            summ = ev.get("metrics_vs_baseline") if isinstance(ev.get("metrics_vs_baseline"), dict) else ev.get("summary")
            if isinstance(summ, str) and summ.strip():
                return summ.strip()
            if isinstance(summ, dict):
                parts: list[str] = []
                if "cells" in summ:
                    ok = summ.get("ok", 0)
                    ob = summ.get("over_budget", 0)
                    to = summ.get("timeout", 0)
                    parts.append(f"{summ['cells']} cells ({ok} ok, {ob} over, {to} TO)")
                mv_q = summ.get("median_mean_vis_vs_qem")
                mv_b = summ.get("median_mean_vis_vs_blender")
                if mv_q is not None or mv_b is not None:
                    q_s = f"{mv_q:.2f}x QEM" if isinstance(mv_q, (int, float)) else "-"
                    b_s = f"{mv_b:.2f}x BL" if isinstance(mv_b, (int, float)) else "-"
                    parts.append(f"mvis {q_s} / {b_s}")
                if isinstance(summ.get("median_sil_iou_min"), (int, float)):
                    parts.append(f"sil {summ['median_sil_iou_min']:.3f}")
                if isinstance(summ.get("median_normal_dev_deg"), (int, float)):
                    parts.append(f"ndev {summ['median_normal_dev_deg']:.1f}deg")
                vq = summ.get("vs_qem")
                if isinstance(vq, dict):
                    parts.append(f"vsQEM {vq.get('win',0)}W/{vq.get('tie',0)}T/{vq.get('loss',0)}L")
                vb = summ.get("vs_blender")
                if isinstance(vb, dict):
                    parts.append(f"vsBL {vb.get('win',0)}W/{vb.get('tie',0)}T/{vb.get('loss',0)}L")
                if isinstance(summ.get("median_wall_s"), (int, float)):
                    parts.append(f"{summ['median_wall_s']:.2f}s")
                if parts:
                    return " · ".join(parts)
            # Fallback: compact key=value summary excluding sheet paths
            cleaned = {k: v for k, v in ev.items() if k not in ("sheets", "sheet_path", "models")}
            return json.dumps(cleaned, sort_keys=True) if cleaned else ""
        return str(ev)

    def norm_candidates(cands: list[dict[str, Any]]) -> list[dict[str, Any]]:
        out = []
        for c in cands:
            cid = c.get("recipe_id") or c.get("card_id") or c.get("arm_id") or c.get("id") or "unknown"
            st = str(c.get("status") or "untested")
            ev = c.get("evidence")
            ev_text = format_evidence(ev)
            models = ev.get("models") or [] if isinstance(ev, dict) else []
            out.append({
                "id": str(cid),
                "file": sanitize_path(c.get("file") or c.get("recipe_file")),
                "status": st,
                "status_bucket": classify_candidate_status(st),
                "evidence": ev_text,
                "models": models,
            })
        return out

    if isinstance(raw.get("root"), dict):
        root_id = str(raw["root"].get("id") or f"{tree_id}.root")

        def walk(node: dict[str, Any], parent_id: str | None = None, via_when: str | None = None) -> None:
            nid = str(node.get("id") or "node")
            full_id = f"{tree_id}:{nid}"
            cands = norm_candidates(node.get("candidates") or [])
            is_leaf = bool(cands) or not (node.get("branches") or [])
            entry = {
                "id": full_id,
                "raw_id": nid,
                "tree": tree_id,
                "question": node.get("question"),
                "computed_by": node.get("computed_by"),
                "is_leaf": is_leaf,
                "candidates": cands,
            }
            nodes.append(entry)
            if parent_id is not None:
                edges.append({"from": parent_id, "to": full_id, "when": via_when or ""})
            if is_leaf:
                leaves.append(entry)
            for b in node.get("branches") or []:
                when = str(b.get("when") or b.get("label") or "")
                child = b.get("node")
                if isinstance(child, dict):
                    walk(child, full_id, when)
                elif isinstance(child, str):
                    edges.append({"from": full_id, "to": f"{tree_id}:{child}", "when": when})

        walk(raw["root"])
        root_full = f"{tree_id}:{root_id}"
    elif isinstance(raw.get("nodes"), list):
        root_id = str(raw.get("root") or (raw["nodes"][0]["id"] if raw["nodes"] else "root"))
        root_full = f"{tree_id}:{root_id}"
        for node in raw["nodes"]:
            nid = str(node.get("id") or "node")
            full_id = f"{tree_id}:{nid}"
            cands = norm_candidates(node.get("candidates") or [])
            is_leaf = bool(cands) or not (node.get("branches") or [])
            entry = {
                "id": full_id,
                "raw_id": nid,
                "tree": tree_id,
                "question": node.get("question"),
                "computed_by": node.get("computed_by"),
                "is_leaf": is_leaf,
                "candidates": cands,
            }
            nodes.append(entry)
            if is_leaf:
                leaves.append(entry)
            for b in node.get("branches") or []:
                when = str(b.get("when") or b.get("label") or "")
                target = b.get("node") or b.get("to")
                if isinstance(target, str):
                    edges.append({"from": full_id, "to": f"{tree_id}:{target}", "when": when})
    else:
        return {}

    return {
        "id": tree_id,
        "file": path.relative_to(repo).as_posix(),
        "lane": raw.get("lane") or "",
        "schema": raw.get("schema") or "",
        "root": root_full,
        "node_count": len(nodes),
        "leaf_count": len(leaves),
        "nodes": nodes,
        "edges": edges,
        "leaves": leaves,
    }


def classify_candidate_status(st: str) -> str:
    s = st.lower()
    if "blocked" in s:
        return "blocked"
    if "bad" in s or "worse" in s or "fail" in s:
        return "tested-bad"
    if "best" in s or "validated" in s or "recommended" in s:
        return "tested-best"
    if "ok" in s or "fallback" in s or "prototype" in s or "baseline" in s:
        return "tested-ok"
    return "untested"


def collect_file_recipes(repo: Path) -> dict[str, list[dict[str, Any]]]:
    """Collect all file recipes under recipes/**/*.json (excluding recipes/tree/)."""
    families: dict[str, list[dict[str, Any]]] = {}
    rec_dir = repo / "recipes"
    if not rec_dir.is_dir():
        return families
    for p in sorted(rec_dir.rglob("*.json")):
        rel = p.relative_to(repo).as_posix()
        parts = p.relative_to(rec_dir).parts
        if parts and parts[0] == "tree":
            continue
        if p.name == "routing_v0.json":
            continue
        fam = parts[0] if len(parts) > 1 else "root"
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            continue
        steps = [s.get("module") for s in d.get("steps", []) if isinstance(s, dict) and s.get("do") == "run" and s.get("module")]
        blocked = bool(d.get("blocked") or d.get("status") == "blocked" or not steps)
        families.setdefault(fam, []).append({
            "id": str(d.get("id") or p.stem),
            "file": rel,
            "doc": str(d.get("doc") or ""),
            "status": "blocked" if blocked else "runnable",
            "steps": steps,
            "missing_blocks": d.get("missing_blocks") or [],
        })
    return families


def collect_trees(repo: Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Collect all recipes/tree/*.json decision trees + budgets summary."""
    trees: list[dict[str, Any]] = []
    budgets_summary: dict[str, Any] = {"entries": 0, "named_targets": 0, "file": None}
    tree_dir = repo / "recipes/tree"
    if not tree_dir.is_dir():
        return trees, budgets_summary
    for p in sorted(tree_dir.glob("*.json")):
        if p.name == "budgets.json":
            raw = strip_urls(json.loads(p.read_text(encoding="utf-8")))
            budgets_summary = {
                "file": p.relative_to(repo).as_posix(),
                "entries": len(raw.get("entries", [])),
                "named_targets": len(raw.get("named_targets", {})),
                "sample_targets": sorted(list((raw.get("named_targets") or {}).keys()))[:12],
            }
            continue
        if p.name in ("topology_rules.json", "budgets_crowd.json"):
            continue
        parsed = parse_tree_file(p, repo)
        if parsed:
            trees.append(parsed)
    return trees, budgets_summary


def build_module_layout(
    cli_modules: dict[str, Any],
    curated: dict[str, Any],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], int]:
    """Build positioned nodes for Stage Modules (Layer 4 left) and Builtin/File Recipes (Layer 4 right).

    Returns (module_nodes, all_mods, io_summary_nodes, band_h) where band_h is the height the module columns
    need below MODULE_BAND_TOP; the region is sized from it so every count fits.
    """
    annotations = curated.get("module_annotations", {})
    live_mods = cli_modules.get("modules", [])
    live_ids = {m["id"] for m in live_mods}

    # Combine live main modules + unmerged branch modules (skip branch module if already on main)
    all_mods: list[dict[str, Any]] = []
    for m in live_mods:
        ann = annotations.get(m["id"], {})
        all_mods.append({
            "id": m["id"],
            "node_id": f"mod:{m['id']}",
            "kind": m.get("kind", "Transform"),
            "state": "main-rust",
            "summary": m.get("summary", ""),
            "inputs": m.get("inputs") or [],
            "provides": m.get("provides") or [],
            "classes": m.get("classes") or [],
            "cost": m.get("cost", ""),
            "bytes_per_tri": m.get("bytes_per_tri"),
            "connectivity": m.get("connectivity", ""),
            "determinism": m.get("determinism", ""),
            "licence": m.get("licence", ""),
            "catalogue": m.get("catalogue") or [],
            "params": m.get("params") or [],
            "lanes": ann.get("lanes", ["L1b-3 / L1b-4"]),
            "defects": ann.get("defects", []),
            "files": [f"crates/fymesher-core/src/modules/"],
        })
    for bm in curated.get("branch_modules", []):
        if bm["id"] in live_ids:
            continue
        all_mods.append({
            "id": bm["id"],
            "node_id": f"mod:{bm['id']}",
            "kind": bm.get("kind", "Transform"),
            "state": bm.get("state", "on-branch"),
            "summary": bm.get("summary", ""),
            "inputs": bm.get("inputs") or [],
            "provides": bm.get("provides") or [],
            "classes": bm.get("classes") or [],
            "cost": bm.get("cost", ""),
            "bytes_per_tri": None,
            "connectivity": "",
            "determinism": "Exact",
            "licence": "Permissive",
            "catalogue": [],
            "params": [],
            "lanes": [bm.get("lane", "branch")],
            "defects": [],
            "files": bm.get("files", []),
        })

    # Group into 4 crisp columns inside Band 3 Left (x = 38 .. 1110, y = 960 .. 1255)
    # Col 1: Analysis (x=38), Col 2: Transform A (x=294), Col 3: Transform B (x=550), Col 4: Metric + IO/Parked (x=806)
    analysis = sorted([m for m in all_mods if m["kind"] == "Analysis"], key=lambda x: x["id"])
    transforms = sorted([m for m in all_mods if m["kind"] == "Transform"], key=lambda x: x["id"])
    metrics = sorted([m for m in all_mods if m["kind"] == "Metric"], key=lambda x: x["id"])

    half_t = (len(transforms) + 1) // 2
    trans_a = transforms[:half_t]
    trans_b = transforms[half_t:]

    module_nodes: list[dict[str, Any]] = []

    def place_col(items: list[dict[str, Any]], col_x: int, start_y: int, w: int = 242, h: int = 38, gap: int = 8) -> None:
        for idx, m in enumerate(items):
            in_kinds = [f"{i['kind']}" + ("" if i.get("required") else "?") for i in m["inputs"]]
            out_kinds = list(m["provides"])
            slot_line = ""
            if in_kinds or out_kinds:
                slot_line = f"in:[{','.join(in_kinds) or 'Tri'}] -> [{','.join(out_kinds) or 'Tri'}]"
            else:
                slot_line = f"{m['kind']} · {m['cost'] or 'Core'}"
            module_nodes.append({
                "id": m["node_id"],
                "module_id": m["id"],
                "group": "grp_modules",
                "layer": "modules",
                "kind": m["kind"],
                "title": m["id"],
                "subtitle": slot_line,
                "state": m["state"],
                "x": col_x,
                "y": start_y + idx * (h + gap),
                "w": w,
                "h": h,
                "description": m["summary"],
                "module_meta": m,
                "files": m["files"],
                "lanes": m["lanes"],
                "defects": m["defects"],
            })

    place_col(analysis, 38, 976, w=238, h=38, gap=8)
    # Place IO Loaders/Writers + CLI-only/Parked right below Analysis in Col 1
    io_y = 976 + len(analysis) * 46 + 10
    loaders = cli_modules.get("loaders", [])
    writers = cli_modules.get("writers", [])
    io_items = [
        {
            "id": "io:loaders_writers",
            "group": "grp_modules",
            "layer": "modules",
            "kind": "IO",
            "title": f"IO: {len(loaders)} Loaders · {len(writers)} Writers",
            "subtitle": "in: obj,gltf | out: obj,glb,vis,quad",
            "state": "main-rust",
            "x": 38,
            "y": io_y,
            "w": 238,
            "h": 42,
            "description": "Registered Registry loaders and writers. Loaders: "
            + ", ".join(f"{l['id']} ({'/'.join(l['extensions'])})" for l in loaders)
            + ". Writers: "
            + ", ".join(f"{w['id']} ({'/'.join(w['extensions']) or 'dir'})" for w in writers)
            + ".",
            "evidence": [
                "PLY / STL loaders planned in L13",
                "Attribute carry (UV0/NORMAL/COLOR_0) planned in P3-io",
            ],
            "files": ["crates/fymesher-core/src/registry.rs", "crates/fymesher-core/src/drivers/base_io.rs"],
            "lanes": ["L1b-2", "L1b-4", "Planned: L13"],
        }
    ]
    for idx, extra in enumerate(curated.get("cli_only_and_parked", [])):
        io_items.append({
            "id": extra["id"],
            "group": "grp_modules",
            "layer": "modules",
            "kind": extra["kind"],
            "title": extra["title"],
            "subtitle": extra["subtitle"],
            "state": extra["state"],
            "x": 38 + (idx % 1) * 0,
            "y": io_y + 50 + idx * 44,
            "w": 238,
            "h": 38,
            "description": extra["description"],
            "files": extra.get("files", []),
            "lanes": [extra["kind"]],
            "owner_questions": extra.get("owner_questions", []),
        })

    # Wait: keep Col 1 height aligned nicely with 6 rows (max y ~ 1255).
    # Analysis has 4 items (y=976..1152), io_y = 1164 -> put IO summary + Parked Route B cleanly in Col 4 below Metrics!
    # Let's check exact row counts:
    # Col 1 (x=38): Analysis (4) + CLI-only/IO (2: io:loaders_writers, cli:voxel) -> 6 items!
    # Col 2 (x=290): Transform A (6 items) -> 6 items!
    # Col 3 (x=542): Transform B (6 items) -> 6 items!
    # Col 4 (x=794): Metric (5 items) + mod_quadwild (Parked Route B, 1 item) -> 6 items!
    # Every single column has EXACTLY 6 crisp rows (y = 976, 1022, 1068, 1114, 1160, 1206 -> bottom = 1244)! ZERO OVERFLOW!
    voxel_on_main = "voxel.remesh" in live_ids
    col1_extra = [
        io_items[0],
        {
            **io_items[1],
            "title": "CLI: voxel + bench-score",
            "subtitle": "L4a ladder · L2a/c scorer · main",
            "description": (
                "Standalone CLI commands on main: fymesher voxel (also registered as module voxel.remesh) and fymesher bench-score (CLI-only metric evaluator)."
                if voxel_on_main
                else "Standalone CLI commands on main not yet wrapped as builtin core modules (voxel.remesh wrapper is on branch FYM-I1; bench-score stays CLI-only)."
            ),
            "files": ["crates/fymesher-core/src/voxel/", "crates/fymesher-cli/src/bench_score.rs"],
        },
    ]
    col1_extra[0]["y"] = MODULE_BAND_TOP + len(analysis) * 46
    col1_extra[0]["h"] = 38
    col1_extra[1]["y"] = MODULE_BAND_TOP + (len(analysis) + 1) * 46
    col1_extra[1]["h"] = 38

    # FYM-I12: 6 rows of 38+8 fit the 346 px region; a 7th row (23 modules) needed the tighter 36+4 pitch
    # FYM-UV1m: 15 transforms -> 8 rows: 32+3 fit (976 + 7 * 35 + 32 = 1253 <= 1260)
    # GLM-D9F (audit D9 P2-1): 17 transforms -> 9 rows overflowed that fixed ladder. The pitch is now derived
    # from the row count (fit_rows): the two transform columns share one pitch, rows keep the 38 px box while
    # they fit, then the box shrinks with a 3 px gap down to MODULE_ROW_H_MIN. A stack that does not fit even
    # at that floor makes the region grow (band_h below) instead of shrinking boxes further.
    t_h, t_gap = fit_rows(len(trans_a), MODULE_BAND_TOP, MODULE_BAND_BOTTOM)
    place_col(trans_a, 290, MODULE_BAND_TOP, w=238, h=t_h, gap=t_gap)
    place_col(trans_b, 542, MODULE_BAND_TOP, w=238, h=t_h, gap=t_gap)
    place_col(metrics, 794, MODULE_BAND_TOP, w=238, h=38, gap=8)
    parked_qw = dict(io_items[3])
    parked_qw["x"] = 794
    parked_qw["y"] = MODULE_BAND_TOP + len(metrics) * 46
    parked_qw["w"] = 238
    parked_qw["h"] = 38

    module_nodes.extend(col1_extra)
    module_nodes.append(parked_qw)
    # Height the layer-4 band needs for the tallest module column (the recipes side is laid out for the
    # fixed 976 .. 1260 band). Collect_map_data turns this into the region height.
    band_h = max(
        (n["y"] + n["h"] for n in module_nodes if n["x"] < 1062),
        default=MODULE_BAND_BOTTOM,
    ) - MODULE_BAND_TOP
    return module_nodes, all_mods, [io_items[0]], band_h


def build_recipe_layout(
    cli_recipes: dict[str, Any],
    file_recipes: dict[str, list[dict[str, Any]]],
    curated: dict[str, Any],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Build positioned nodes for all Builtin Recipes + File-Recipe Family cards (Band 3 Right, x=1062..2240)."""
    recs = sorted(cli_recipes.get("recipes", []), key=lambda r: r["id"])
    recipe_nodes: list[dict[str, Any]] = []
    recipe_edges: list[dict[str, Any]] = []

    # 21 builtin recipes -> 3 columns x 7 rows (x = 1062, 1320, 1578; w = 246, h = 32, gap = 7 -> y = 976 .. 1242!)
    rows_per_col = 7
    for idx, r in enumerate(recs):
        col = idx // rows_per_col
        row = idx % rows_per_col
        step_mods = [s["module"] for s in r.get("steps", []) if s.get("do") == "run" and s.get("module")]
        saves = [s.get("writer") or s.get("path") for s in r.get("steps", []) if s.get("do") == "save"]
        chain_str = " -> ".join(step_mods) if step_mods else "(none)"
        rid = r["id"]
        uri = r.get("uri") or f"builtin:{rid}"
        node_id = f"rec:{rid}"
        recipe_nodes.append({
            "id": node_id,
            "recipe_id": rid,
            "uri": uri,
            "group": "grp_recipes",
            "layer": "modules",
            "kind": "BuiltinRecipe",
            "title": uri,
            "subtitle": chain_str if len(chain_str) <= 34 else chain_str[:31] + "...",
            "state": "main-rust",
            "x": 1062 + col * 256,
            "y": 976 + row * 39,
            "w": 244,
            "h": 33,
            "description": r.get("doc", ""),
            "recipe_meta": {
                "id": rid,
                "uri": uri,
                "alias": r.get("alias"),
                "budget": r.get("budget"),
                "load": r.get("load"),
                "steps": r.get("steps", []),
                "module_chain": step_mods,
                "saves": saves,
            },
            "files": [f"crates/fymesher-core/recipes/{rid.replace('-', '_')}.json"],
            "lanes": ["L1b-3 / L1b-4 / L5a / D1 / D2"],
        })
        for sm in dict.fromkeys(step_mods):
            recipe_edges.append({
                "from": node_id,
                "to": f"mod:{sm}",
                "layer": "modules",
                "label": "uses",
                "kind": "recipe_link",
            })

    # File-recipe families column (x = 1838, w = 400, stacked neatly inside y = 976 .. 1244)
    extra_fams = curated.get("recipe_families_extra", [])
    total_fams = 1 + len(extra_fams)
    # FYM-A13: a 7th family (recipes/attrs) must still fit inside y = 976 .. 1260
    fam_h = 33 if total_fams >= 7 else 39 if total_fams >= 6 else 46
    fam_step = 40 if total_fams >= 7 else 45 if total_fams >= 6 else 54
    spec_list = file_recipes.get("spec", [])
    spec_run = sum(1 for x in spec_list if x["status"] == "runnable")
    spec_blk = sum(1 for x in spec_list if x["status"] == "blocked")
    fam_cards: list[dict[str, Any]] = [
        {
            "id": "fam_spec_r4a",
            "group": "grp_recipes",
            "layer": "modules",
            "kind": "RecipeFamily",
            "title": "Spec Recipes R01..R46 (FYM-R4a)",
            "subtitle": f"{len(spec_list)} cards ({spec_run} runnable · {spec_blk} blocked) · main",
            "state": "main-spike",
            "x": 1838,
            "y": 976,
            "w": 400,
            "h": fam_h,
            "description": "Practitioner-sourced router spec encoded as runnable JSON recipes (862 scored cells across 10 models x 3 budgets). Click to browse every card (R01..R46), its module chain, and blocked reasons.",
            "file_recipes": spec_list,
            "files": ["recipes/spec/", "recipes/tree/spec_tree.json", "docs/RECIPE_TREE_spec.md"],
            "lanes": ["FYM-R4a"],
        }
    ]
    for idx, extra_fam in enumerate(extra_fams):
        # If the family has already merged onto main, enrich from live file_recipes
        live_key = extra_fam.get("family_key") or (extra_fam["id"].split("_")[1] if "_" in extra_fam["id"] else "")
        live_list = file_recipes.get(live_key, [])
        state = "main-spike" if live_list else extra_fam["state"]
        fam_cards.append({
            "id": extra_fam["id"],
            "group": "grp_recipes",
            "layer": "modules",
            "kind": "RecipeFamily",
            "title": extra_fam["title"],
            "subtitle": extra_fam["subtitle"] if not live_list else f"{len(live_list)} recipes · main",
            "state": state,
            "x": 1838,
            "y": 976 + (idx + 1) * fam_step,
            "w": 400,
            "h": fam_h,
            "description": extra_fam["summary"],
            "file_recipes": live_list,
            "files": extra_fam.get("files", []),
            "lanes": [extra_fam.get("lane", "")],
        })

    return recipe_nodes, fam_cards, recipe_edges


def collect_map_data(
    repo: Path,
    curated_path: Path,
    cli_bin: str | None = None,
    modules_json: Path | None = None,
    recipes_json: Path | None = None,
    git_sha: str | None = None,
    embed_git_sha: bool = True,
) -> dict[str, Any]:
    """Assemble the complete factual + curated map dataset."""
    curated = json.loads(curated_path.read_text(encoding="utf-8"))
    cli_modules, cli_recipes, cli_source = load_cli_facts(repo, cli_bin, modules_json, recipes_json)
    file_recipes = collect_file_recipes(repo)
    trees, budgets_summary = collect_trees(repo)
    if git_sha is not None:
        main_sha: str | None = git_sha.strip() or None
    elif embed_git_sha:
        main_sha = detect_main_sha(repo, None)
    else:
        main_sha = None

    module_nodes, all_mods, _, module_band_h = build_module_layout(cli_modules, curated)
    recipe_nodes, fam_cards, recipe_edges = build_recipe_layout(cli_recipes, file_recipes, curated)

    # Flatten all decision leaves from live repo trees so tests & UI can index every single one
    all_tree_leaves: list[dict[str, Any]] = []
    for t in trees:
        for lf in t["leaves"]:
            all_tree_leaves.append(lf)

    # Attach live leaves to each of the 6 Decision Class cards
    class_nodes: list[dict[str, Any]] = []
    for card in curated["decision_class_cards"]:
        prefixes = card.get("tree_keys", [])
        matched_leaves = [
            lf for lf in all_tree_leaves
            if any(lf["id"].startswith(p) or (p.endswith(":") and lf["tree"] == p[:-1]) for p in prefixes)
        ]
        # Attach structure leaves for cad/kitbash appropriately
        if card["id"] == "cls_cad":
            matched_leaves = [
                lf for lf in all_tree_leaves
                if lf["id"].startswith("spec:cad")
                or lf["raw_id"] in (
                    "leaf_structure_emit_low_budget",
                    "leaf_structure_emit_mid_budget",
                    "leaf_smooth_or_fillet_fallback",
                    "leaf_clean_cad_qem_preferred",
                    "leaf_all_residual_fallback",
                )
            ]
        elif card["id"] == "cls_kitbash":
            matched_leaves = [
                lf for lf in all_tree_leaves
                if lf["id"].startswith("spec:kitbash")
                or lf["raw_id"] in (
                    "leaf_multipart_hybrid_high_cov",
                    "leaf_multipart_vis_cull_then_voxel",
                    "leaf_multipart_low_cov_fallback",
                )
            ]
        elif card["id"] == "cls_sculpt":
            matched_leaves = [
                lf for lf in all_tree_leaves
                if lf["id"].startswith("spec:sculpt")
                or lf["tree"] in ("template", "rings")
                or lf["raw_id"] == "leaf_organic_or_scan_fallback"
            ]
        node_copy = dict(card)
        node_copy["group"] = "grp_decision"
        node_copy["layer"] = "decision"
        node_copy["subtitle"] = card["cut"]
        node_copy["description"] = card["summary"]
        node_copy["matched_leaves"] = matched_leaves
        class_nodes.append(node_copy)

    # Assemble all canvas nodes
    nodes: list[dict[str, Any]] = []
    nodes.extend(curated["pipeline_nodes"])
    nodes.extend(curated["decision_hub_nodes"])
    nodes.extend(class_nodes)
    nodes.extend(curated["function_search_nodes"])
    nodes.extend(curated.get("status_nodes", []))
    nodes.extend(module_nodes)
    nodes.extend(recipe_nodes)
    nodes.extend(fam_cards)

    edges: list[dict[str, Any]] = list(curated["curated_edges"]) + recipe_edges

    # Compute counts per layer
    layer_counts: dict[str, dict[str, int]] = {}
    for lyr in curated["layers"]:
        lid = lyr["id"]
        if lid == "plan":
            layer_counts[lid] = {
                "boxes": len(nodes),
                "arrows": 0,
                "quotes": sum(len(n.get("owner_quotes", [])) for n in nodes),
                "maths": len(curated["maths_problems"]),
                "questions": len(curated["owner_questions"]),
                "defects": sum(len(n.get("defects", [])) for n in nodes),
            }
        else:
            layer_counts[lid] = {
                "boxes": sum(1 for n in nodes if n.get("layer") == lid),
                "arrows": sum(1 for e in edges if e.get("layer") == lid),
            }

    n_live_mods = len(cli_modules.get("modules", []))
    n_branch_mods = len(all_mods) - n_live_mods
    branch_mod_str = f" (+{n_branch_mods} branch)" if n_branch_mods else ""
    n_builtin_recs = len(cli_recipes.get("recipes", []))
    n_file_recs = sum(len(v) for v in file_recipes.values())
    n_file_fams = len(file_recipes)

    # Optional curated field: the status board may grow downwards (more rows of boxes). Default keeps the old geometry.
    status_h = int(curated.get("status_region_h", 322))
    # GLM-D9F (audit D9 P2-1): the module region is sized by what its columns need. 346 px is the historic
    # height (band 976 .. 1260 = 284 px below the 62 px header); a taller stack grows the region and pushes
    # the status board (region + its curated nodes) down by the same amount, so nothing ever overflows.
    MODULES_REGION_Y = 914
    MODULES_REGION_H_MIN = 346
    modules_h = max(MODULES_REGION_H_MIN, (MODULE_BAND_TOP - MODULES_REGION_Y) + module_band_h)
    modules_dy = modules_h - MODULES_REGION_H_MIN
    status_y = 1276 + modules_dy
    if modules_dy:
        for n in nodes:
            if n.get("layer") == "status":
                n["y"] += modules_dy
    canvas_h = max(1616, status_y + status_h + 18)

    data: dict[str, Any] = {
        "schema": "fymesher.map_data/1",
        "meta": curated["meta"],
        "states": curated["states"],
        "layers": curated["layers"],
        "layer_counts": layer_counts,
        "canvas": {
            "width": 2280,
            "height": canvas_h,
            "regions": [
                {"id": "grp_pipeline_all", "layer": "pipeline", "title": "1 · PIPELINE — Entry Points -> Checked IO -> Clean -> Analysis -> Router -> Recipes -> Glue -> Bench-Score -> Output & UV/Bake", "x": 18, "y": 16, "w": 2244, "h": 244},
                {"id": "grp_decision", "layer": "decision", "title": "2 · DECISION MAP — Unified Routing Tree (recipes/tree/*.json) + routing_v0 + Explicit Search (Arbiter & MCTS)", "x": 18, "y": 276, "w": 1254, "h": 622},
                {"id": "grp_funcsearch", "layer": "funcsearch", "title": "3 · FUNCTION SEARCH FAMILY — CSG · Sweeps/4D · Ring Landmarks · 9 Templates · UV & Colour · Two Glues", "x": 1290, "y": 276, "w": 972, "h": 622},
                {"id": "grp_modules_all", "layer": "modules", "title": f"4 · MODULES + RECIPES — {n_live_mods} Registered Rust Modules{branch_mod_str} · IO · {n_builtin_recs} Builtin Chains · {n_file_recs} File Recipes ({n_file_fams} Families)", "x": 18, "y": MODULES_REGION_Y, "w": 2244, "h": modules_h},
                {"id": "grp_status", "layer": "status", "title": "4b · STATUS BOARD — what is built, in validation, or only planned: lane by lane, goals, worker pipeline, what changed", "x": 18, "y": status_y, "w": 2244, "h": status_h},
            ],
        },
        "nodes": nodes,
        "edges": edges,
        "modules": all_mods,
        "builtin_recipes": cli_recipes.get("recipes", []),
        "file_recipes": file_recipes,
        "decision_trees": trees,
        "tree_leaves": all_tree_leaves,
        "budgets_summary": budgets_summary,
        "branch_trees_summary": curated.get("branch_trees_summary", {}),
        "maths_problems": curated["maths_problems"],
        "owner_questions": curated["owner_questions"],
        "path_presets": curated["path_presets"],
        "cli_modules_raw": cli_modules,
        "cli_recipes_raw": cli_recipes,
    }
    if main_sha is not None:
        data["generated_from_main"] = main_sha
    return strip_urls(data)


def validate_no_leaks(text: str, label: str) -> None:
    """Fail loudly if any private path or external http(s) URL sneaks into generated output."""
    for pat in FORBIDDEN_PRIVACY_PATTERNS:
        m = pat.search(text)
        if m:
            raise ValueError(f"{label}: forbidden private/host pattern matched: {m.group(0)!r}")
    m_url = URL_RE.search(text)
    if m_url:
        raise ValueError(f"{label}: external http(s) URL found: {m_url.group(0)!r}")


HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>__TITLE__</title>
<style>
:root {
  --bg: #0a0f1a;
  --panel: #0f172a;
  --panel2: #131e35;
  --border: #1e2d48;
  --text: #e2e8f0;
  --muted: #94a3b8;
  --dim: #64748b;
  --accent: #38bdf8;
  --amber: #f59e0b;
  --emerald: #22c55e;
  --crimson: #ef4444;
  --violet: #a78bfa;
  --font-ui: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Liberation Sans", sans-serif;
  --font-mono: ui-monospace, "Cascadia Mono", "Fira Code", "DejaVu Sans Mono", monospace;
}
* { box-sizing: border-box; margin: 0; padding: 0; }
html, body {
  width: 100%; height: 100%; overflow: hidden;
  background: var(--bg); color: var(--text);
  font-family: var(--font-ui); font-size: 13px;
  -webkit-font-smoothing: antialiased;
}
#app { display: flex; flex-direction: column; width: 100vw; height: 100vh; }

/* Toolbar */
#toolbar {
  height: 50px; min-height: 50px; padding: 0 12px;
  background: var(--panel); border-bottom: 1px solid var(--border);
  display: flex; align-items: center; gap: 8px; z-index: 20;
  overflow-x: auto; overflow-y: hidden;
}
.brand {
  display: flex; align-items: baseline; gap: 7px; padding-right: 10px;
  border-right: 1px solid var(--border); white-space: nowrap;
}
.brand h1 { font-size: 15px; font-weight: 700; letter-spacing: 0.02em; color: #f8fafc; }
.brand .sha { font-family: var(--font-mono); font-size: 11px; color: var(--accent); background: #0c233a; padding: 2px 6px; border-radius: 4px; border: 1px solid #1e3a5f; }
.tb-group { display: flex; align-items: center; gap: 4px; padding-right: 8px; border-right: 1px solid var(--border); white-space: nowrap; }
.tb-group:last-child { border-right: none; padding-right: 0; }
.btn {
  background: #162238; color: var(--text); border: 1px solid #263959;
  border-radius: 5px; padding: 4px 8px; font-size: 11.5px; font-family: var(--font-ui);
  cursor: pointer; transition: background 0.12s, border-color 0.12s, opacity 0.12s;
  display: inline-flex; align-items: center; gap: 5px; white-space: nowrap;
}
.btn:hover { background: #1e3050; border-color: #3b5984; }
.btn.active { background: #153252; border-color: var(--accent); color: #f0f9ff; }
.btn.layer-btn .dot { width: 8px; height: 8px; border-radius: 50%; display: inline-block; }
.btn.layer-btn:not(.active) { opacity: 0.45; }
select.ctrl, input.ctrl {
  background: #0b1323; color: var(--text); border: 1px solid #263959;
  border-radius: 5px; padding: 4px 8px; font-size: 11.5px; font-family: var(--font-ui);
  outline: none;
}
select.ctrl:focus, input.ctrl:focus { border-color: var(--accent); }
#search-wrap { position: relative; }
#search-input { width: 215px; }
#search-results {
  position: fixed; top: 52px; left: 50%; transform: translateX(-50%);
  width: 520px; max-height: 380px; overflow-y: auto;
  background: #0f172a; border: 1px solid #334e78; border-radius: 8px;
  box-shadow: 0 18px 40px rgba(0,0,0,0.65); z-index: 60; display: none;
}
.sr-item {
  padding: 7px 11px; border-bottom: 1px solid #1a2842; cursor: pointer;
  display: flex; justify-content: space-between; align-items: center; gap: 10px;
}
.sr-item:hover { background: #172742; }
.sr-title { font-weight: 600; font-size: 12px; color: #f1f5f9; }
.sr-sub { font-size: 11px; color: var(--muted); white-space: nowrap; overflow: hidden; text-overflow: ellipsis; max-width: 340px; }
.sr-tag { font-family: var(--font-mono); font-size: 10px; padding: 1px 6px; border-radius: 4px; background: #1e293b; color: #cbd5e1; white-space: nowrap; }

/* Workspace */
#workspace { flex: 1; display: flex; position: relative; overflow: hidden; }
#canvas-wrap {
  flex: 1; position: relative; overflow: hidden; cursor: grab;
  background: radial-gradient(circle at 25% 18%, #101b30 0%, #0a0f1a 68%);
}
#canvas-wrap.panning { cursor: grabbing; }
svg#map-svg { width: 100%; height: 100%; display: block; user-select: none; }

/* SVG styling */
.region-bg { fill: rgba(15, 23, 42, 0.72); stroke: #243656; stroke-width: 1.4; rx: 12; }
.region-hdr { fill: #132038; stroke: #243656; stroke-width: 1; }
.region-title { fill: #cbd5e1; font-size: 13.5px; font-weight: 700; letter-spacing: 0.03em; }
.region-btn { cursor: pointer; }
.region-btn rect { fill: #1d3153; stroke: #3b5984; rx: 4; }
.region-btn:hover rect { fill: #284472; }
.region-btn text { fill: #e2e8f0; font-family: var(--font-mono); font-size: 11px; font-weight: 700; text-anchor: middle; }

.node-g { cursor: pointer; transition: opacity 0.15s; }
.node-g .box { stroke-width: 1.6; rx: 8; transition: filter 0.15s, stroke-width 0.15s; }
.node-g:hover .box { filter: brightness(1.18); stroke-width: 2.3; }
.node-g.selected .box { stroke: #f8fafc !important; stroke-width: 2.8 !important; filter: drop-shadow(0 0 8px rgba(56,189,248,0.55)); }
.node-g.dimmed { opacity: 0.16; }
.node-g.path-hot .box { stroke: #38bdf8 !important; stroke-width: 2.8 !important; filter: drop-shadow(0 0 10px rgba(56,189,248,0.65)); }
.node-g.hover-in .box { stroke: #38bdf8 !important; stroke-width: 2.5 !important; }
.node-g.hover-out .box { stroke: #fbbf24 !important; stroke-width: 2.5 !important; }
.node-title { fill: #f8fafc; font-size: 12.8px; font-weight: 700; pointer-events: none; }
.node-title.compact { font-size: 11.4px; font-family: var(--font-mono); font-weight: 600; }
.node-sub { fill: #94a3b8; font-size: 10.6px; pointer-events: none; }
.node-sub.mono { font-family: var(--font-mono); font-size: 10px; }
.mini-leaf-row { pointer-events: none; }
.mini-leaf-bg { fill: rgba(10, 15, 26, 0.55); stroke: rgba(148, 163, 184, 0.18); rx: 4; }
.mini-leaf-lbl { fill: #cbd5e1; font-size: 9.8px; font-weight: 600; }
.mini-leaf-win { fill: #94a3b8; font-family: var(--font-mono); font-size: 9.3px; }
.badge-pill rect { rx: 4; }
.badge-pill text { font-family: var(--font-mono); font-size: 9.2px; font-weight: 700; text-anchor: middle; pointer-events: none; }

.edge-path { fill: none; stroke-width: 1.5; transition: opacity 0.15s, stroke-width 0.15s; pointer-events: stroke; }
.edge-path.kind-flow { stroke: #476891; }
.edge-path.kind-tree { stroke: #1e6078; }
.edge-path.kind-route { stroke: #7e4fb3; }
.edge-path.kind-glue { stroke: #2c8a7c; }
.edge-path.kind-decline { stroke: #945252; stroke-dasharray: 5,3; }
.edge-path.kind-search { stroke: #c2821c; stroke-dasharray: 5,3; }
.edge-path.kind-feedback { stroke: #b45309; stroke-dasharray: 4,3; opacity: 0.72; }
.edge-path.kind-cross { stroke: #3b638a; stroke-dasharray: 3,3; opacity: 0.65; }
.edge-path.kind-recipe_link { stroke: #1e4b3c; stroke-width: 1.1; opacity: 0; pointer-events: none; }
.edge-path.dimmed { opacity: 0.08 !important; }
.edge-path.hot-in { stroke: #38bdf8 !important; stroke-width: 2.8 !important; opacity: 1 !important; }
.edge-path.hot-out { stroke: #fbbf24 !important; stroke-width: 2.8 !important; opacity: 1 !important; }
.edge-path.path-hot { stroke: #38bdf8 !important; stroke-width: 3 !important; opacity: 1 !important; stroke-dasharray: 9,4; }
.edge-lbl-g { pointer-events: none; opacity: 0; transition: opacity 0.15s; }
.edge-lbl-g.visible { opacity: 1; }
.edge-lbl-g rect { fill: #0a0f1a; fill-opacity: 0.92; stroke: #334e78; stroke-width: 0.8; rx: 3; }
.edge-lbl-g text { fill: #e2e8f0; font-family: var(--font-mono); font-size: 9.5px; text-anchor: middle; }

/* Floating Path Trace Banner */
#path-banner {
  position: absolute; bottom: 12px; left: 12px; max-width: 680px;
  background: rgba(15, 23, 42, 0.96); border: 1px solid var(--accent);
  border-radius: 8px; padding: 10px 14px; z-index: 25;
  box-shadow: 0 12px 30px rgba(0,0,0,0.6); display: none;
}
#path-banner h3 { font-size: 12.5px; color: var(--accent); margin-bottom: 5px; display: flex; justify-content: space-between; align-items: center; }
#path-banner ol { margin-left: 16px; font-size: 11.5px; line-height: 1.48; color: #dbeafe; }
#path-banner li { margin-bottom: 2px; }

/* Side Inspector Panel */
#inspector {
  width: 430px; min-width: 430px; max-width: 42vw;
  background: var(--panel); border-left: 1px solid var(--border);
  display: none; flex-direction: column; overflow: hidden; z-index: 30;
  box-shadow: -8px 0 28px rgba(0,0,0,0.45);
}
#inspector.open { display: flex; }
#insp-header {
  padding: 12px 14px; background: var(--panel2); border-bottom: 1px solid var(--border);
  display: flex; justify-content: space-between; align-items: flex-start; gap: 10px;
}
#insp-title { font-size: 15px; font-weight: 700; color: #f8fafc; line-height: 1.25; }
#insp-badges { display: flex; flex-wrap: wrap; gap: 5px; margin-top: 6px; }
.pill {
  font-family: var(--font-mono); font-size: 10px; font-weight: 700;
  padding: 2px 7px; border-radius: 99px; border: 1px solid transparent;
}
#insp-close {
  background: #1e293b; color: #cbd5e1; border: 1px solid #334155;
  border-radius: 5px; width: 26px; height: 26px; cursor: pointer; font-size: 15px; flex-shrink: 0;
}
#insp-close:hover { background: #334155; color: #fff; }
#insp-body { flex: 1; overflow-y: auto; padding: 12px 14px 20px; display: flex; flex-direction: column; gap: 12px; }
.sec { background: #0c1425; border: 1px solid #1b2a45; border-radius: 7px; padding: 9px 11px; }
.sec h4 {
  font-size: 10.5px; text-transform: uppercase; letter-spacing: 0.06em;
  color: var(--muted); margin-bottom: 6px; font-weight: 700;
}
.sec p, .sec li { font-size: 12px; line-height: 1.48; color: #dbe5f1; }
.sec ul { margin-left: 16px; }
.sec li { margin-bottom: 3px; }
.honesty-box {
  background: rgba(245, 158, 11, 0.12); border: 1px solid #f59e0b;
  border-radius: 6px; padding: 8px 10px; font-size: 11.5px; color: #fde68a; line-height: 1.45;
}
.defect-item {
  background: rgba(239, 68, 68, 0.11); border-left: 3px solid #ef4444;
  padding: 6px 8px; border-radius: 4px; margin-bottom: 5px; font-size: 11.5px; color: #fecaca;
}
.quote-item {
  background: rgba(245, 158, 11, 0.09); border-left: 3px solid #f59e0b;
  padding: 6px 8px; border-radius: 4px; margin-bottom: 5px; font-size: 11.5px; color: #fef3c7; font-style: italic;
}
.quote-date { font-style: normal; font-family: var(--font-mono); font-size: 10px; color: #fbbf24; display: block; margin-bottom: 2px; }
.math-item {
  background: rgba(167, 139, 250, 0.10); border-left: 3px solid #a78bfa;
  padding: 6px 8px; border-radius: 4px; margin-bottom: 5px; font-size: 11.5px; color: #ede9fe;
}
.oq-item {
  background: rgba(56, 189, 248, 0.10); border-left: 3px solid #38bdf8;
  padding: 6px 8px; border-radius: 4px; margin-bottom: 5px; font-size: 11.5px; color: #e0f2fe;
}
.kv-table { width: 100%; border-collapse: collapse; font-size: 11px; }
.kv-table th, .kv-table td { text-align: left; padding: 4px 6px; border-bottom: 1px solid #1a2842; vertical-align: top; }
.kv-table th { color: var(--muted); font-weight: 600; font-family: var(--font-mono); font-size: 10px; }
.kv-table td { color: #e2e8f0; }
.mono { font-family: var(--font-mono); font-size: 11px; }
.chip-list { display: flex; flex-wrap: wrap; gap: 5px; }
.chip {
  font-family: var(--font-mono); font-size: 10.5px; padding: 2px 7px; border-radius: 4px;
  background: #16233b; border: 1px solid #294066; color: #bae6fd; cursor: pointer;
}
.chip:hover { background: #1e3559; border-color: var(--accent); }
.chip.static { cursor: default; color: #cbd5e1; }
.st-best { background: #0f3326; color: #4ade80; border-color: #22c55e; }
.st-ok { background: #0e2e36; color: #2dd4bf; border-color: #14b8a6; }
.st-bad { background: #3b1318; color: #f87171; border-color: #ef4444; }
.st-blk { background: #262230; color: #cbd5e1; border-color: #64748b; }
.st-unt { background: #272213; color: #fbbf24; border-color: #d97706; }
.leaf-card {
  background: #0a101d; border: 1px solid #1d2d4a; border-radius: 6px;
  padding: 7px 9px; margin-bottom: 6px;
}
.leaf-card-hdr { font-family: var(--font-mono); font-size: 11px; font-weight: 700; color: #7dd3fc; margin-bottom: 4px; }
.cand-row { font-size: 11px; padding: 3px 0; border-top: 1px dashed #1a2740; }

/* Bottom Legend Bar */
#legend {
  height: 34px; min-height: 34px; padding: 0 12px;
  background: var(--panel); border-top: 1px solid var(--border);
  display: flex; align-items: center; justify-content: space-between; gap: 12px;
  font-size: 11px; color: var(--muted); overflow-x: auto; white-space: nowrap; z-index: 20;
}
.leg-items { display: flex; align-items: center; gap: 11px; }
.leg-item { display: inline-flex; align-items: center; gap: 5px; }
.swatch { width: 12px; height: 9px; border-radius: 2px; border: 1.5px solid; display: inline-block; }
.foot-meta { font-family: var(--font-mono); font-size: 10.5px; color: #7dd3fc; }
</style>
</head>
<body>
<div id="app">
  <div id="toolbar">
    <div class="brand">
      <h1>fymesher map</h1>
      <span class="sha" id="sha-badge">__SHA_BADGE__</span>
    </div>

    <div class="tb-group" id="layer-toggles"></div>

    <div class="tb-group">
      <label for="path-select" style="font-size:11px;color:var(--muted);">Path:</label>
      <select id="path-select" class="ctrl">
        <option value="">— off (browse all) —</option>
      </select>
    </div>

    <div class="tb-group" id="search-wrap">
      <input id="search-input" class="ctrl" type="text" placeholder="Search boxes, modules, leaves... (/)" autocomplete="off">
    </div>

    <div class="tb-group">
      <button class="btn" id="btn-expand-trees" title="Expand or collapse all __LEAF_COUNT__ merged decision-tree leaves below Band 4b">Tree Leaves (__LEAF_COUNT__) +</button>
      <button class="btn" id="btn-fit" title="Fit overview">Fit</button>
      <button class="btn" id="btn-zin" title="Zoom in">+</button>
      <button class="btn" id="btn-zout" title="Zoom out">−</button>
      <span id="zoom-pct" class="mono" style="font-size:11px;color:var(--muted);min-width:36px;text-align:right;">100%</span>
    </div>
  </div>

  <div id="search-results"></div>

  <div id="workspace">
    <div id="canvas-wrap">
      <svg id="map-svg">
        <defs>
          <pattern id="dot-grid" width="24" height="24" patternUnits="userSpaceOnUse">
            <circle cx="1.5" cy="1.5" r="1" fill="#18243a" />
          </pattern>
          <marker id="arr-default" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
            <path d="M 0 1.5 L 10 5 L 0 8.5 z" fill="#5b7ea8" />
          </marker>
          <marker id="arr-in" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
            <path d="M 0 1 L 10 5 L 0 9 z" fill="#38bdf8" />
          </marker>
          <marker id="arr-out" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
            <path d="M 0 1 L 10 5 L 0 9 z" fill="#fbbf24" />
          </marker>
          <marker id="arr-decline" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
            <path d="M 0 1.5 L 10 5 L 0 8.5 z" fill="#b86b6b" />
          </marker>
          <marker id="arr-search" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
            <path d="M 0 1.5 L 10 5 L 0 8.5 z" fill="#d99726" />
          </marker>
        </defs>
        <g id="viewport">
          <rect id="grid-bg" x="-1600" y="-1200" width="6000" height="7500" fill="url(#dot-grid)" />
          <g id="regions-layer"></g>
          <g id="edges-layer"></g>
          <g id="nodes-layer"></g>
          <g id="edge-labels-layer"></g>
          <g id="full-tree-layer"></g>
        </g>
      </svg>

      <div id="path-banner">
        <h3>
          <span id="path-banner-title">Active Route</span>
          <button class="btn" id="path-clear-btn" style="padding:2px 7px;font-size:10.5px;">Clear</button>
        </h3>
        <ol id="path-banner-steps"></ol>
      </div>
    </div>

    <aside id="inspector">
      <div id="insp-header">
        <div>
          <div id="insp-title">Node</div>
          <div id="insp-badges"></div>
        </div>
        <button id="insp-close" title="Close (Esc)">×</button>
      </div>
      <div id="insp-body"></div>
    </aside>
  </div>

  <div id="legend">
    <div class="leg-items" id="legend-states"></div>
    <div class="leg-items">
      <span class="leg-item"><span style="color:#fbbf24;font-weight:700;">★</span> Project direction</span>
      <span class="leg-item"><span style="color:#c4b5fd;font-weight:700;">P1-P5</span> Maths</span>
      <span class="leg-item"><span style="color:#f87171;font-weight:700;">!</span> Known defect</span>
      <span class="leg-item"><span style="color:#7dd3fc;font-weight:700;">?</span> Question</span>
    </div>
    <div class="foot-meta" id="foot-meta"></div>
  </div>
</div>

<script id="map-data" type="application/json">__MAP_DATA_JSON__</script>
<script>
(function() {
  "use strict";
  const DATA = JSON.parse(document.getElementById("map-data").textContent);
  const svg = document.getElementById("map-svg");
  const SVG_NS = svg.namespaceURI;
  const viewport = document.getElementById("viewport");
  const regionsLayer = document.getElementById("regions-layer");
  const edgesLayer = document.getElementById("edges-layer");
  const nodesLayer = document.getElementById("nodes-layer");
  const edgeLabelsLayer = document.getElementById("edge-labels-layer");
  const fullTreeLayer = document.getElementById("full-tree-layer");
  const canvasWrap = document.getElementById("canvas-wrap");
  const inspector = document.getElementById("inspector");

  const nodeById = new Map();
  DATA.nodes.forEach(n => nodeById.set(n.id, n));

  const layerColor = {};
  DATA.layers.forEach(l => { layerColor[l.id] = l.color; });

  const state = {
    layers: { pipeline: true, decision: true, funcsearch: true, modules: true, status: true, plan: true },
    collapsed: {},
    expandFullTrees: false,
    selectedId: null,
    hoveredId: null,
    activePathId: "",
    tx: 0, ty: 0, scale: 1
  };

  function el(tag, attrs, parent) {
    const node = document.createElementNS(SVG_NS, tag);
    if (attrs) {
      for (const [k, v] of Object.entries(attrs)) {
        if (v !== undefined && v !== null) node.setAttribute(k, String(v));
      }
    }
    if (parent) parent.appendChild(node);
    return node;
  }

  function escHtml(s) {
    return String(s == null ? "" : s)
      .replace(/&/g, "&amp;").replace(/</g, "&lt;")
      .replace(/>/g, "&gt;").replace(/"/g, "&quot;");
  }

  function stateStyle(stKey, layerId) {
    if (state.layers.plan && DATA.states[stKey]) {
      return DATA.states[stKey];
    }
    const c = layerColor[layerId] || "#38bdf8";
    return { fill: "#101b30", stroke: c, accent: c, dash: "", label: layerId };
  }

  function isNodeVisible(n) {
    if (!state.layers[n.layer]) return false;
    if (n.layer === "pipeline" && state.collapsed["grp_pipeline_all"]) return false;
    if (n.layer === "decision" && state.collapsed["grp_decision"]) return false;
    if (n.layer === "funcsearch" && state.collapsed["grp_funcsearch"]) return false;
    if (n.layer === "modules" && state.collapsed["grp_modules_all"]) return false;
    if (n.layer === "status" && state.collapsed["grp_status"]) return false;
    return true;
  }

  function anchorPoint(a, b) {
    const acx = a.x + a.w / 2, acy = a.y + a.h / 2;
    const bcx = b.x + b.w / 2, bcy = b.y + b.h / 2;
    const dx = bcx - acx, dy = bcy - acy;
    let p1, p2;
    if (Math.abs(dx) * 0.85 > Math.abs(dy)) {
      p1 = dx >= 0 ? [a.x + a.w, acy] : [a.x, acy];
      p2 = dx >= 0 ? [b.x, bcy] : [b.x + b.w, bcy];
      const bend = Math.max(22, Math.min(72, Math.abs(p2[0] - p1[0]) * 0.42));
      const c1x = dx >= 0 ? p1[0] + bend : p1[0] - bend;
      const c2x = dx >= 0 ? p2[0] - bend : p2[0] + bend;
      return { d: `M ${p1[0]} ${p1[1]} C ${c1x} ${p1[1]}, ${c2x} ${p2[1]}, ${p2[0]} ${p2[1]}`, mx: (p1[0]+p2[0])/2, my: (p1[1]+p2[1])/2 };
    } else {
      p1 = dy >= 0 ? [acx, a.y + a.h] : [acx, a.y];
      p2 = dy >= 0 ? [bcx, b.y] : [bcx, b.y + b.h];
      const bend = Math.max(20, Math.min(64, Math.abs(p2[1] - p1[1]) * 0.45));
      const c1y = dy >= 0 ? p1[1] + bend : p1[1] - bend;
      const c2y = dy >= 0 ? p2[1] - bend : p2[1] + bend;
      return { d: `M ${p1[0]} ${p1[1]} C ${p1[0]} ${c1y}, ${p2[0]} ${c2y}, ${p2[0]} ${p2[1]}`, mx: (p1[0]+p2[0])/2, my: (p1[1]+p2[1])/2 };
    }
  }

  function routeEdge(e, a, b) {
    // Clean orthogonal gutter routing so arrows never slice across box text
    if (e.from === "pipe_analysis" && e.to === "dec_root") {
      const sx = a.x + a.w * 0.35, sy = a.y + a.h;
      const tx = b.x + b.w * 0.5, ty = b.y;
      return { d: `M ${sx} ${sy} L ${sx} 262 L ${tx} 262 L ${tx} ${ty}`, mx: (sx + tx) / 2, my: 256 };
    }
    if (e.from === "pipe_router" && e.to === "dec_root") {
      const sx = a.x + a.w * 0.25, sy = a.y + a.h;
      const tx = b.x + b.w * 0.72, ty = b.y;
      return { d: `M ${sx} ${sy} L ${sx} 268 L ${tx} 268 L ${tx} ${ty}`, mx: (sx + tx) / 2, my: 264 };
    }
    if (e.from === "pipe_score" && (e.to === "dec_arbiter" || e.to === "dec_mcts")) {
      const sx = a.x + a.w * 0.35, sy = a.y + a.h;
      const tx = b.x + b.w * 0.55, ty = b.y;
      const chY = e.to === "dec_arbiter" ? 264 : 268;
      return { d: `M ${sx} ${sy} L ${sx} ${chY} L ${tx} ${chY} L ${tx} ${ty}`, mx: (sx + tx) / 2, my: chY - 6 };
    }
    if ((e.from === "dec_arbiter" || e.from === "dec_mcts") && e.to === "pipe_router") {
      const sx = a.x + a.w * 0.25, sy = a.y;
      const tx = b.x + b.w * 0.72, ty = b.y + b.h;
      const chY = 254;
      return { d: `M ${sx} ${sy} L ${sx} ${chY} L ${tx} ${chY} L ${tx} ${ty}`, mx: (sx + tx) / 2, my: chY - 6 };
    }
    // Decision root -> 6 class cards via clean PCB tree bus in gutters (y=417, x=28/439/849, y=655)
    if (e.from === "dec_root" && e.to.startsWith("cls_")) {
      const sx = a.x + a.w * 0.45, sy = a.y + a.h;
      const tx = b.x + b.w * 0.5, ty = b.y;
      if (e.to === "cls_scan") return { d: `M ${sx} ${sy} L ${sx} 417 L ${tx} 417 L ${tx} ${ty}`, mx: tx, my: 414 };
      if (e.to === "cls_sculpt") return { d: `M ${sx} ${sy} L ${sx} 417 L ${tx} 417 L ${tx} ${ty}`, mx: (sx + tx) / 2, my: 414 };
      if (e.to === "cls_cad") return { d: `M ${sx} ${sy} L ${sx} 417 L ${tx} 417 L ${tx} ${ty}`, mx: tx - 80, my: 414 };
      if (e.to === "cls_kitbash") return { d: `M ${sx} ${sy} L ${sx} 417 L 28 417 L 28 655 L ${tx} 655 L ${tx} ${ty}`, mx: 130, my: 652 };
      if (e.to === "cls_thin") return { d: `M ${sx} ${sy} L ${sx} 417 L 439 417 L 439 655 L ${tx} 655 L ${tx} ${ty}`, mx: 540, my: 652 };
      if (e.to === "cls_authored") return { d: `M ${sx} ${sy} L ${sx} 417 L 849 417 L 849 655 L ${tx} 655 L ${tx} ${ty}`, mx: 950, my: 652 };
    }
    // Decision -> Function Search through central corridor x=1281
    if (e.from === "cls_cad" && e.to === "fs_csg") {
      const sx = a.x + a.w, sy = a.y + 46;
      const tx = b.x, ty = b.y + 62;
      return { d: `M ${sx} ${sy} L 1281 ${sy} L 1281 ${ty} L ${tx} ${ty}`, mx: 1281, my: (sy + ty) / 2 };
    }
    if (e.from === "cls_sculpt" && e.to === "fs_rings") {
      const sx = a.x + a.w * 0.72, sy = a.y;
      const tx = b.x, ty = b.y + 44;
      return { d: `M ${sx} ${sy} L ${sx} 412 L 1285 412 L 1285 ${ty} L ${tx} ${ty}`, mx: 1285, my: 448 };
    }
    if (e.from === "cls_sculpt" && e.to === "fs_templates") {
      const sx = a.x + a.w * 0.80, sy = a.y;
      const tx = b.x + 80, ty = b.y;
      return { d: `M ${sx} ${sy} L ${sx} 412 L 1285 412 L 1285 442 L ${tx} 442 L ${tx} ${ty}`, mx: 1560, my: 439 };
    }
    // Function Search internal orthogonal gutter routing (x=1301 left, x=1775 center, y=442/574/706)
    if (e.from === "fs_templates" && e.to === "fs_rings") {
      const sy = a.y + a.h * 0.5;
      return { d: `M ${a.x} ${sy} L ${b.x + b.w} ${sy}`, mx: (a.x + b.x + b.w) / 2, my: sy - 10 };
    }
    if (e.from === "fs_colour" && e.to === "fs_uv") {
      const sy = a.y + a.h * 0.5;
      return { d: `M ${a.x} ${sy} L ${b.x + b.w} ${sy}`, mx: (a.x + b.x + b.w) / 2, my: sy - 10 };
    }
    if (e.from === "fs_bridge" && e.to === "fs_voxel_glue") {
      const sy = a.y + a.h * 0.55;
      return { d: `M ${a.x + a.w} ${sy} L ${b.x} ${sy}`, mx: (a.x + a.w + b.x) / 2, my: sy - 10 };
    }
    if (e.from === "fs_colour" && e.to === "fs_rings") {
      const sx = a.x + 42, sy = a.y;
      const tx = b.x + b.w - 42, ty = b.y + b.h;
      return { d: `M ${sx} ${sy} L ${sx} 574 L ${tx} 574 L ${tx} ${ty}`, mx: 1775, my: 570 };
    }
    if (e.from === "fs_csg" && e.to === "fs_voxel_glue") {
      const sx = a.x + a.w, sy = a.y + 84;
      const tx = b.x + 76, ty = b.y;
      return { d: `M ${sx} ${sy} L 1775 ${sy} L 1775 706 L ${tx} 706 L ${tx} ${ty}`, mx: 1775, my: 520 };
    }
    if (e.from === "fs_csg" && e.to === "fs_bridge") {
      const sx = a.x, sy = a.y + 92;
      const tx = b.x, ty = b.y + 42;
      return { d: `M ${sx} ${sy} L 1301 ${sy} L 1301 ${ty} L ${tx} ${ty}`, mx: 1301, my: 580 };
    }
    if (e.from === "fs_csg" && e.to === "fs_uv") {
      const sx = a.x, sy = a.y + 78;
      const tx = b.x, ty = b.y + 52;
      return { d: `M ${sx} ${sy} L 1296 ${sy} L 1296 ${ty} L ${tx} ${ty}`, mx: 1296, my: 510 };
    }
    if (e.from === "fs_sweeps" && e.to === "fs_bridge") {
      const sx = a.x, sy = a.y + 92;
      const tx = b.x + b.w - 36, ty = b.y;
      return { d: `M ${sx} ${sy} L 1779 ${sy} L 1779 706 L ${tx} 706 L ${tx} ${ty}`, mx: 1779, my: 550 };
    }
    if (e.from === "fs_rings" && e.to === "fs_bridge") {
      const sx = a.x + a.w - 18, sy = a.y + a.h;
      const tx = b.x + b.w - 64, ty = b.y;
      return { d: `M ${sx} ${sy} L ${sx} 574 L 1771 574 L 1771 706 L ${tx} 706 L ${tx} ${ty}`, mx: 1771, my: 640 };
    }
    if (e.from === "fs_rings" && e.to === "fs_uv") {
      const sx = a.x + a.w * 0.45;
      return { d: `M ${sx} ${a.y + a.h} L ${sx} ${b.y}`, mx: sx, my: (a.y + a.h + b.y) / 2 };
    }
    if (e.from === "fs_templates" && e.to === "fs_bridge") {
      const sx = a.x + 26, sy = a.y + a.h;
      const tx = b.x + b.w - 96, ty = b.y;
      return { d: `M ${sx} ${sy} L ${sx} 574 L 1775 574 L 1775 706 L ${tx} 706 L ${tx} ${ty}`, mx: 1730, my: 702 };
    }
    if (e.from === "fs_templates" && e.to === "fs_uv") {
      const sx = a.x + 14, sy = a.y + a.h;
      const tx = b.x + b.w - 14, ty = b.y;
      return { d: `M ${sx} ${sy} L ${sx} 571 L ${tx} 571 L ${tx} ${ty}`, mx: 1775, my: 568 };
    }
    // Function Search -> Pipeline cross-band via outer right gutter x=2250 or central vertical gutter x=1280
    if (e.from === "fs_uv" && e.to === "pipe_output") {
      const sx = a.x + a.w * 0.5, sy = a.y + a.h;
      const tx = b.x + b.w * 0.72, ty = b.y + b.h;
      return { d: `M ${sx} ${sy} L ${sx} 703 L 2250 703 L 2250 258 L ${tx} 258 L ${tx} ${ty}`, mx: 2210, my: 252 };
    }
    if ((e.from === "fs_bridge" || e.from === "fs_voxel_glue") && e.to === "pipe_glue") {
      const sx = a.x + a.w * 0.5, sy = a.y + a.h;
      const tx = b.x + b.w * 0.5, ty = b.y + b.h;
      const chY = e.from === "fs_bridge" ? 892 : 896;
      const gx = 1280;
      return { d: `M ${sx} ${sy} L ${sx} ${chY} L ${gx} ${chY} L ${gx} 260 L ${tx} 260 L ${tx} ${ty}`, mx: 1450, my: 254 };
    }
    return anchorPoint(a, b);
  }

  function renderAll() {
    regionsLayer.innerHTML = "";
    edgesLayer.innerHTML = "";
    nodesLayer.innerHTML = "";
    edgeLabelsLayer.innerHTML = "";
    fullTreeLayer.innerHTML = "";

    // 1. Regions
    for (const reg of DATA.canvas.regions) {
      if (!state.layers[reg.layer]) continue;
      const isCol = !!state.collapsed[reg.id];
      const h = isCol ? 38 : reg.h;
      const g = el("g", { "data-region": reg.id }, regionsLayer);
      el("rect", { class: "region-bg", x: reg.x, y: reg.y, width: reg.w, height: h }, g);
      el("rect", { class: "region-hdr", x: reg.x, y: reg.y, width: reg.w, height: 34, rx: 10 }, g);
      el("rect", { fill: layerColor[reg.layer] || "#38bdf8", x: reg.x + 12, y: reg.y + 11, width: 10, height: 12, rx: 3 }, g);
      const t = el("text", { class: "region-title", x: reg.x + 30, y: reg.y + 22 }, g);
      t.textContent = reg.title;

      // Collapse button
      const btn = el("g", { class: "region-btn" }, g);
      el("rect", { x: reg.x + reg.w - 34, y: reg.y + 7, width: 24, height: 20 }, btn);
      const bt = el("text", { x: reg.x + reg.w - 22, y: reg.y + 21 }, btn);
      bt.textContent = isCol ? "+" : "−";
      btn.addEventListener("click", ev => {
        ev.stopPropagation();
        state.collapsed[reg.id] = !state.collapsed[reg.id];
        renderAll();
      });

      // Sub-column headers inside Band 4 (Modules + Recipes)
      if (reg.id === "grp_modules_all" && !isCol) {
        const nAnalysis = DATA.modules.filter(m => m.kind === "Analysis").length;
        const transMods = DATA.modules.filter(m => m.kind === "Transform");
        const halfT = Math.floor((transMods.length + 1) / 2);
        const transB = transMods.slice(halfT);
        const transBBranch = transB.filter(m => m.state !== "main-rust").length;
        const nMetrics = DATA.modules.filter(m => m.kind === "Metric").length;
        const nBuiltin = DATA.builtin_recipes.length;
        const nFams = DATA.nodes.filter(n => n.kind === "RecipeFamily").length;
        const subHdrs = [
          { x: 38, txt: `ANALYSIS (${nAnalysis}) + IO / CLI` },
          { x: 290, txt: `TRANSFORM A (${halfT})` },
          { x: 542, txt: transBBranch ? `TRANSFORM B (${transB.length - transBBranch} main + ${transBBranch} branch)` : `TRANSFORM B (${transB.length})` },
          { x: 794, txt: `METRICS (${nMetrics}) + PARKED (1)` },
          { x: 1062, txt: `${nBuiltin} BUILTIN RECIPES (click to trace modules)` },
          { x: 1838, txt: `FILE RECIPE FAMILIES (${nFams} on main)` }
        ];
        for (const sh of subHdrs) {
          const st = el("text", { x: sh.x, y: 966, fill: "#7dd3fc", "font-size": "10.5", "font-weight": "700", "letter-spacing": "0.05em" }, g);
          st.textContent = sh.txt;
        }
        el("line", { x1: 1046, y1: 954, x2: 1046, y2: 1248, stroke: "#243656", "stroke-width": 1.2, "stroke-dasharray": "4,3" }, g);
      }
      if (reg.id === "grp_funcsearch" && !isCol) {
        el("line", { x1: 1306, y1: 712, x2: 2246, y2: 712, stroke: "#2b3e63", "stroke-width": 1.1, "stroke-dasharray": "5,4" }, g);
        const gt = el("text", { x: 1312, y: 725, fill: "#94a3b8", "font-size": "10.2", "font-weight": "700", "letter-spacing": "0.06em" }, g);
        gt.textContent = "TWO GLUE TARGETS — SIMPLE GAPS (BRIDGE) VS AMORPHOUS REMAINDER (VOXEL)";
      }
    }

    // 2. Edges
    DATA.edges.forEach((e, idx) => {
      const a = nodeById.get(e.from);
      const b = nodeById.get(e.to);
      if (!a || !b || !isNodeVisible(a) || !isNodeVisible(b)) return;
      if (!state.layers[e.layer]) return;
      const geom = routeEdge(e, a, b);
      const marker = e.kind === "decline" ? "url(#arr-decline)" : (e.kind === "search" || e.kind === "feedback") ? "url(#arr-search)" : "url(#arr-default)";
      const path = el("path", {
        class: `edge-path kind-${e.kind || "flow"}`,
        d: geom.d,
        "marker-end": marker,
        "data-from": e.from,
        "data-to": e.to,
        "data-idx": idx
      }, edgesLayer);

      if (e.label && e.kind !== "recipe_link") {
        const lg = el("g", { class: "edge-lbl-g", "data-from": e.from, "data-to": e.to }, edgeLabelsLayer);
        const lw = Math.max(46, e.label.length * 5.8 + 10);
        el("rect", { x: geom.mx - lw / 2, y: geom.my - 9, width: lw, height: 15 }, lg);
        const lt = el("text", { x: geom.mx, y: geom.my + 2 }, lg);
        lt.textContent = e.label;
      }
    });

    // 3. Nodes
    for (const n of DATA.nodes) {
      if (!isNodeVisible(n)) continue;
      const st = stateStyle(n.state, n.layer);
      const g = el("g", { class: "node-g", "data-id": n.id }, nodesLayer);

      el("rect", {
        class: "box",
        x: n.x, y: n.y, width: n.w, height: n.h,
        fill: st.fill, stroke: st.stroke,
        "stroke-dasharray": st.dash || undefined
      }, g);

      // Left state stripe
      el("rect", {
        x: n.x + 1, y: n.y + 4, width: 4, height: Math.max(8, n.h - 8),
        rx: 2, fill: st.stroke
      }, g);

      const compact = n.h <= 42;
      // GLM-D9F: rows shrunk below 34 px (module columns follow the module count) anchor their two text lines to the
      // box bottom so the subtitle stays inside the box; 34 .. 42 px keep the original top-anchored offsets.
      const tight = compact && n.h < 34;
      const tx = n.x + 12;
      const title = el("text", {
        class: compact ? "node-title compact" : "node-title",
        x: tx, y: tight ? n.y + n.h - 15 : (compact ? n.y + 16 : n.y + 20)
      }, g);
      title.textContent = truncate(n.title, Math.floor((n.w - 22) / (compact ? 6.4 : 6.7)));

      // Subtitle lines
      const subLines = String(n.subtitle || "").split("\n").filter(Boolean);
      const maxSub = compact ? 1 : (n.mini_leaves ? 1 : 2);
      subLines.slice(0, maxSub).forEach((ln, i) => {
        const stEl = el("text", {
          class: compact ? "node-sub mono" : "node-sub",
          x: tx, y: tight ? n.y + n.h - 3 : (compact ? n.y + 30 : (n.y + 37 + i * 14.5))
        }, g);
        stEl.textContent = truncate(ln, Math.floor((n.w - 18) / (compact ? 5.9 : 5.2)));
      });

      // Mini-leaves inside the 6 Decision Class cards
      if (n.mini_leaves && n.mini_leaves.length) {
        const startY = n.y + 52;
        const rowH = 29;
        n.mini_leaves.slice(0, 5).forEach((ml, i) => {
          const ry = startY + i * (rowH + 3);
          const rg = el("g", { class: "mini-leaf-row" }, g);
          el("rect", { class: "mini-leaf-bg", x: n.x + 10, y: ry, width: n.w - 20, height: rowH }, rg);
          const dotCol = ml.status === "tested-best" ? "#22c55e" : ml.status === "tested-ok" ? "#14b8a6" : ml.status === "tested-bad" ? "#ef4444" : "#94a3b8";
          el("circle", { cx: n.x + 19, cy: ry + 14.5, r: 3.5, fill: dotCol }, rg);
          const l1 = el("text", { class: "mini-leaf-lbl", x: n.x + 28, y: ry + 12.5 }, rg);
          l1.textContent = truncate(ml.label, 48);
          const l2 = el("text", { class: "mini-leaf-win", x: n.x + 28, y: ry + 24.5 }, rg);
          l2.textContent = truncate(ml.winner, 54);
        });
      }

      // Function Search compact evidence line (positioned cleanly ABOVE any bottom-right honesty tag)
      if (n.layer === "funcsearch" && n.evidence && n.evidence.length) {
        const divY = n.y + 62;
        el("line", { x1: n.x + 12, y1: divY, x2: n.x + n.w - 12, y2: divY, stroke: "rgba(148,163,184,0.18)", "stroke-width": 0.9 }, g);
        const evT = el("text", { class: "node-sub mono", x: n.x + 12, y: divY + 14, fill: "#cbd5e1" }, g);
        evT.textContent = truncate(n.evidence[0], Math.floor((n.w - 24) / 5.9));
        if (n.h >= 135 && n.evidence[1]) {
          const evT2 = el("text", { class: "node-sub mono", x: n.x + 12, y: divY + 29, fill: "#94a3b8" }, g);
          evT2.textContent = truncate(n.evidence[1], Math.floor((n.w - 24) / 5.9));
        }
        if (state.layers.plan) {
          const pill = el("g", { class: "badge-pill" }, g);
          const label = st.short || st.label;
          const pw = label.length * 5.5 + 12;
          el("rect", { x: n.x + 12, y: n.y + n.h - 21, width: pw, height: 15, fill: "rgba(10,15,26,0.72)", stroke: st.stroke, "stroke-width": 0.9 }, pill);
          const pt = el("text", { x: n.x + 12 + pw / 2, y: n.y + n.h - 10.5, fill: st.accent }, pill);
          pt.textContent = label;
        }
      }

      // Pipeline bottom-left subtle state pill on taller boxes
      if (n.layer === "pipeline" && n.h >= 90 && state.layers.plan) {
        const pill = el("g", { class: "badge-pill" }, g);
        const label = st.short || st.label;
        const pw = label.length * 5.6 + 12;
        el("rect", { x: n.x + 12, y: n.y + n.h - 24, width: pw, height: 16, fill: "rgba(10,15,26,0.7)", stroke: st.stroke, "stroke-width": 0.9 }, pill);
        const pt = el("text", { x: n.x + 12 + pw / 2, y: n.y + n.h - 13, fill: st.accent }, pill);
        pt.textContent = label;
      }

      // Status Board compact evidence/files + bottom-left state pill
      if (n.layer === "status" && n.h >= 90) {
        const divY = n.y + 52;
        el("line", { x1: n.x + 12, y1: divY, x2: n.x + n.w - 12, y2: divY, stroke: "rgba(148,163,184,0.18)", "stroke-width": 0.9 }, g);
        const line1 = (n.evidence && n.evidence[0]) ? n.evidence[0] : (n.description || "");
        if (line1) {
          const evT = el("text", { class: "node-sub mono", x: n.x + 12, y: divY + 15, fill: "#cbd5e1" }, g);
          evT.textContent = truncate(line1, Math.floor((n.w - 24) / 5.9));
        }
        if (n.files && n.files.length) {
          const flT = el("text", { class: "node-sub mono", x: n.x + 12, y: divY + 30, fill: "#94a3b8" }, g);
          flT.textContent = truncate(n.files.join(" · "), Math.floor((n.w - 24) / 5.9));
        }
        if (state.layers.plan) {
          const pill = el("g", { class: "badge-pill" }, g);
          const label = st.short || st.label;
          const pw = label.length * 5.5 + 12;
          el("rect", { x: n.x + 12, y: n.y + n.h - 21, width: pw, height: 15, fill: "rgba(10,15,26,0.72)", stroke: st.stroke, "stroke-width": 0.9 }, pill);
          const pt = el("text", { x: n.x + 12 + pw / 2, y: n.y + n.h - 10.5, fill: st.accent }, pill);
          pt.textContent = label;
        }
      }

      // Honesty tag (e.g. IN-SAMPLE, RUNNING)
      if (n.honesty_tag) {
        const hpill = el("g", { class: "badge-pill" }, g);
        const pw = n.honesty_tag.length * 5.6 + 10;
        el("rect", { x: n.x + n.w - pw - 8, y: n.y + n.h - 21, width: pw, height: 15, fill: "#3b2208", stroke: "#f59e0b", "stroke-width": 1 }, hpill);
        const pt = el("text", { x: n.x + n.w - pw / 2 - 8, y: n.y + n.h - 10.5, fill: "#fde68a" }, hpill);
        pt.textContent = n.honesty_tag;
      }

      // Layer 5 Overlay Badges (inside top-right for compact rows so they never touch row above; straddling top-right for tall boxes)
      if (state.layers.plan) {
        let bx = n.x + n.w - 6;
        const by = compact ? n.y + 4 : n.y - 7;
        const badges = [];
        if (n.defects && n.defects.length) {
          badges.push({ txt: `!${n.defects.length}`, bg: "#450a0a", bd: "#ef4444", fg: "#fca5a5" });
        }
        if (n.maths && n.maths.length) {
          badges.push({ txt: n.maths.join(","), bg: "#2e1065", bd: "#a78bfa", fg: "#ddd6fe" });
        }
        if (n.owner_questions && n.owner_questions.length) {
          badges.push({ txt: `?${n.owner_questions.length}`, bg: "#082f49", bd: "#38bdf8", fg: "#bae6fd" });
        }
        if (n.owner_quotes && n.owner_quotes.length) {
          badges.push({ txt: `★${n.owner_quotes.length}`, bg: "#451a03", bd: "#f59e0b", fg: "#fde68a" });
        }
        for (const b of badges) {
          const bw = Math.max(20, b.txt.length * 6.2 + 8);
          bx -= bw;
          const pg = el("g", { class: "badge-pill" }, g);
          el("rect", { x: bx, y: by, width: bw, height: 15, fill: b.bg, stroke: b.bd, "stroke-width": 1 }, pg);
          const pt = el("text", { x: bx + bw / 2, y: by + 10.5, fill: b.fg }, pg);
          pt.textContent = b.txt;
          bx -= 4;
        }
      }

      g.addEventListener("mouseenter", () => { state.hoveredId = n.id; applyHighlights(); });
      g.addEventListener("mouseleave", () => { state.hoveredId = null; applyHighlights(); });
      g.addEventListener("click", ev => {
        ev.stopPropagation();
        selectNode(n.id);
      });
    }

    // 4. Optional Expanded Full Decision Trees Drawer (strictly below Band 4b / canvas bottom)
    if (state.expandFullTrees && state.layers.decision) {
      renderFullDecisionTrees(DATA.canvas.height + 8);
    }

    applyHighlights();
  }

  function renderFullDecisionTrees(startY) {
    let curY = startY;
    const totalLeaves = DATA.tree_leaves.length;
    const container = el("g", {}, fullTreeLayer);
    const cols = 4;
    const colW = 536;
    const gapX = 20;

    // Header
    const hdrG = el("g", {}, container);
    let blockY = curY + 46;
    for (const tree of DATA.decision_trees) {
      const th = el("text", { x: 34, y: blockY, fill: "#7dd3fc", "font-size": "13", "font-weight": "700", "font-family": "var(--font-mono)" }, container);
      th.textContent = `${tree.file} (${tree.lane || tree.id}) — ${tree.leaf_count} leaves`;
      blockY += 14;
      tree.leaves.forEach((lf, idx) => {
        const col = idx % cols;
        const row = Math.floor(idx / cols);
        const lx = 34 + col * (colW + gapX);
        const ly = blockY + row * 68;
        const lg = el("g", { class: "node-g", "data-leaf-id": lf.id }, container);
        const topCand = lf.candidates[0];
        const bucket = topCand ? topCand.status_bucket : "untested";
        const stroke = bucket === "tested-best" ? "#22c55e" : bucket === "tested-ok" ? "#14b8a6" : bucket === "tested-bad" ? "#ef4444" : "#64748b";
        el("rect", { class: "box", x: lx, y: ly, width: colW, height: 60, fill: "#0c1425", stroke: stroke }, lg);
        const t1 = el("text", { class: "node-title compact", x: lx + 10, y: ly + 18 }, lg);
        t1.textContent = truncate(lf.id, 62);
        const candStr = lf.candidates.slice(0, 4).map(c => `${c.id}[${c.status_bucket.replace("tested-","")}]`).join(" · ");
        const t2 = el("text", { class: "node-sub mono", x: lx + 10, y: ly + 36 }, lg);
        t2.textContent = truncate(candStr || "(no candidates)", 74);
        const ev = topCand && topCand.evidence ? topCand.evidence : "";
        const t3 = el("text", { class: "node-sub", x: lx + 10, y: ly + 51 }, lg);
        t3.textContent = truncate(ev, 78);
        lg.addEventListener("click", ev2 => {
          ev2.stopPropagation();
          openLeafInspector(lf, tree);
        });
      });
      const rowsUsed = Math.ceil(tree.leaves.length / cols);
      blockY += rowsUsed * 68 + 28;
    }

    const totalH = blockY - curY + 12;
    el("rect", { class: "region-bg", x: 18, y: curY, width: 2244, height: totalH }, hdrG);
    el("rect", { class: "region-hdr", x: 18, y: curY, width: 2244, height: 34, rx: 10 }, hdrG);
    const title = el("text", { class: "region-title", x: 34, y: curY + 22 }, hdrG);
    title.textContent = `EXPANDED DECISION TREE LEAVES — All ${totalLeaves} leaves merged from recipes/tree/*.json (click any leaf to inspect ranked candidates & evidence)`;
  }

  function truncate(s, maxLen) {
    if (s == null) return "";
    const str = String(s);
    return str.length <= maxLen ? str : str.slice(0, Math.max(4, maxLen - 1)) + "…";
  }

  function applyHighlights() {
    const preset = state.activePathId ? DATA.path_presets.find(p => p.id === state.activePathId) : null;
    const activeNodes = new Set();
    if (preset) {
      preset.nodes.forEach(id => activeNodes.add(id));
      (preset.modules || []).forEach(m => activeNodes.add("mod:" + m));
      (preset.recipes || []).forEach(r => activeNodes.add("rec:" + r.replace("builtin:", "")));
    }
    const focus = state.hoveredId || state.selectedId;
    const inNeighbors = new Set();
    const outNeighbors = new Set();
    if (focus) {
      DATA.edges.forEach(e => {
        if (e.to === focus) inNeighbors.add(e.from);
        if (e.from === focus) outNeighbors.add(e.to);
      });
    }

    nodesLayer.querySelectorAll(".node-g").forEach(g => {
      const id = g.getAttribute("data-id");
      g.classList.remove("selected", "dimmed", "path-hot", "hover-in", "hover-out");
      if (id === state.selectedId) g.classList.add("selected");
      if (preset) {
        if (activeNodes.has(id)) g.classList.add("path-hot");
        else g.classList.add("dimmed");
      } else if (state.hoveredId) {
        if (id === state.hoveredId) {}
        else if (inNeighbors.has(id)) g.classList.add("hover-in");
        else if (outNeighbors.has(id)) g.classList.add("hover-out");
        else g.classList.add("dimmed");
      }
    });

    edgesLayer.querySelectorAll(".edge-path").forEach(p => {
      const f = p.getAttribute("data-from");
      const t = p.getAttribute("data-to");
      const isRecLink = p.classList.contains("kind-recipe_link");
      p.classList.remove("dimmed", "hot-in", "hot-out", "path-hot");
      if (preset) {
        if (activeNodes.has(f) && activeNodes.has(t)) {
          p.classList.add("path-hot");
          p.setAttribute("marker-end", "url(#arr-in)");
        } else {
          p.classList.add("dimmed");
        }
      } else if (focus) {
        if (t === focus) {
          p.classList.add("hot-in");
          p.setAttribute("marker-end", "url(#arr-in)");
        } else if (f === focus) {
          p.classList.add("hot-out");
          p.setAttribute("marker-end", "url(#arr-out)");
        } else if (!isRecLink && state.hoveredId) {
          p.classList.add("dimmed");
        }
      }
    });

    edgeLabelsLayer.querySelectorAll(".edge-lbl-g").forEach(lg => {
      const f = lg.getAttribute("data-from");
      const t = lg.getAttribute("data-to");
      const show = (preset && activeNodes.has(f) && activeNodes.has(t)) || (focus && (f === focus || t === focus));
      lg.classList.toggle("visible", !!show);
    });
  }

  function selectNode(id) {
    const n = nodeById.get(id);
    if (!n) return;
    state.selectedId = id;
    applyHighlights();
    openNodeInspector(n);
  }

  function openNodeInspector(n) {
    inspector.classList.add("open");
    document.getElementById("insp-title").textContent = n.title;
    const st = DATA.states[n.state] || { label: n.state, stroke: "#64748b", fill: "#1e293b", accent: "#cbd5e1" };
    const badges = document.getElementById("insp-badges");
    badges.innerHTML =
      `<span class="pill" style="background:${st.fill};border-color:${st.stroke};color:${st.accent}">${escHtml(st.label)}</span>` +
      `<span class="pill" style="background:#142238;border-color:#2b4570;color:#93c5fd">Layer: ${escHtml(n.layer)}</span>` +
      (n.honesty_tag ? `<span class="pill" style="background:#3b2208;border-color:#f59e0b;color:#fde68a">${escHtml(n.honesty_tag)}</span>` : "");

    const body = document.getElementById("insp-body");
    const parts = [];

    if (n.honesty_detail) {
      parts.push(`<div class="honesty-box"><strong>Honesty / Caveat:</strong> ${escHtml(n.honesty_detail)}</div>`);
    }

    if (n.description) {
      parts.push(`<div class="sec"><h4>What it is</h4><p>${escHtml(n.description)}</p></div>`);
    }

    if (n.io_contract) {
      const c = n.io_contract;
      parts.push(`<div class="sec"><h4>I/O · Gate · Glue Handoff</h4>
        <table class="kv-table">
          <tr><th>IN</th><td>${escHtml(c.in)}</td></tr>
          <tr><th>OUT</th><td>${escHtml(c.out)}</td></tr>
          <tr><th>GATE</th><td>${escHtml(c.gate)}</td></tr>
          <tr><th>GLUE</th><td>${escHtml(c.glue)}</td></tr>
        </table></div>`);
    }

    if (n.evidence && n.evidence.length) {
      parts.push(`<div class="sec"><h4>Measured Evidence</h4><ul>${n.evidence.map(e => `<li>${escHtml(e)}</li>`).join("")}</ul></div>`);
    }

    if (n.routing_v0_rules && n.routing_v0_rules.length) {
      parts.push(`<div class="sec"><h4>12 Declarative Predicates (First Match Wins)</h4>
        <ul class="mono" style="font-size:10.5px;">${n.routing_v0_rules.map(r => `<li>${escHtml(r)}</li>`).join("")}</ul></div>`);
    }

    if (n.templates && n.templates.length) {
      parts.push(`<div class="sec"><h4>9 Committed Pure-Quad Templates (FYM-T2)</h4>
        <table class="kv-table">
          <thead><tr><th>ID</th><th>Licence</th><th>LOD0/1/2 Quads</th><th>Size</th></tr></thead>
          <tbody>${n.templates.map(t => `<tr><td class="mono">${escHtml(t.id)}</td><td>${escHtml(t.licence)}</td><td class="mono">${escHtml(t.lods)}</td><td>${escHtml(t.size)}</td></tr>`).join("")}</tbody>
        </table></div>`);
    }

    if (n.module_meta) {
      const m = n.module_meta;
      const ins = (m.inputs || []).map(i => `${i.name}: ${i.kind} (${i.required ? "req" : "opt"}, ${i.scope})`).join("; ") || "TriMesh (main surface)";
      const outs = (m.provides || []).join(", ") || "TriMesh / none";
      parts.push(`<div class="sec"><h4>Module Contract (CLI JSON)</h4>
        <table class="kv-table">
          <tr><th>kind</th><td>${escHtml(m.kind)} · cost=${escHtml(m.cost || "-")} · det=${escHtml(m.determinism || "-")}</td></tr>
          <tr><th>slots in</th><td class="mono">${escHtml(ins)}</td></tr>
          <tr><th>provides</th><td class="mono">${escHtml(outs)}</td></tr>
          <tr><th>classes</th><td class="mono">${escHtml((m.classes || []).join(", "))}</td></tr>
          <tr><th>mem / cat</th><td class="mono">${m.bytes_per_tri ? m.bytes_per_tri + " B/tri" : "-"} · cat: ${escHtml((m.catalogue || []).join(", ") || "-")}</td></tr>
        </table></div>`);
      if (m.params && m.params.length) {
        parts.push(`<div class="sec"><h4>Parameters (${m.params.length})</h4>
          <table class="kv-table">
            <thead><tr><th>param</th><th>default</th><th>doc</th></tr></thead>
            <tbody>${m.params.slice(0, 14).map(p => `<tr><td class="mono">${escHtml(p.name)}</td><td class="mono">${escHtml(p.default)}</td><td>${escHtml(p.doc)}</td></tr>`).join("")}</tbody>
          </table></div>`);
      }
    }

    if (n.recipe_meta) {
      const rm = n.recipe_meta;
      const chainHtml = rm.module_chain.map(mid => `<span class="chip" data-jump="mod:${escHtml(mid)}">${escHtml(mid)}</span>`).join(" → ");
      parts.push(`<div class="sec"><h4>Builtin Recipe Chain</h4>
        <div class="chip-list" style="margin-bottom:6px;">${chainHtml || "(none)"}</div>
        <table class="kv-table">
          <tr><th>URI</th><td class="mono">${escHtml(rm.uri)}${rm.alias ? " (alias " + escHtml(rm.alias) + ")" : ""}</td></tr>
          <tr><th>weld</th><td class="mono">${escHtml(JSON.stringify(rm.load && rm.load.weld || {}))}</td></tr>
          <tr><th>budget</th><td class="mono">${escHtml(JSON.stringify(rm.budget || "none"))}</td></tr>
          <tr><th>saves</th><td class="mono">${escHtml((rm.saves || []).join(", ") || "stdout JSON only")}</td></tr>
        </table></div>`);
    }

    if (n.file_recipes && n.file_recipes.length) {
      parts.push(`<div class="sec"><h4>Recipes in Family (${n.file_recipes.length})</h4>
        <div style="max-height:240px;overflow-y:auto;">${n.file_recipes.map(fr =>
          `<div class="cand-row"><span class="pill ${fr.status === "blocked" ? "st-blk" : "st-ok"}">${escHtml(fr.status)}</span> <span class="mono">${escHtml(fr.id)}</span><div style="color:var(--muted);font-size:10.5px;margin-top:2px;">${escHtml(fr.steps.join(" -> ") || fr.doc.slice(0, 110))}</div></div>`
        ).join("")}</div></div>`);
    }

    if (n.matched_leaves && n.matched_leaves.length) {
      parts.push(`<div class="sec"><h4>Merged Decision Leaves (${n.matched_leaves.length})</h4>
        ${n.matched_leaves.map(lf => renderLeafHtml(lf)).join("")}</div>`);
    }

    if (n.owner_quotes && n.owner_quotes.length) {
      parts.push(`<div class="sec"><h4>Project Directions</h4>
        ${n.owner_quotes.map(q => `<div class="quote-item"><span class="quote-date">${escHtml(q.date)}</span>${escHtml(q.text)}</div>`).join("")}</div>`);
    }

    if (n.maths && n.maths.length) {
      parts.push(`<div class="sec"><h4>Maths Problems (${n.maths.join(", ")})</h4>
        ${n.maths.map(pid => {
          const mp = DATA.maths_problems[pid];
          return mp ? `<div class="math-item"><strong>${escHtml(mp.id)} — ${escHtml(mp.title)}</strong><div class="mono" style="font-size:10px;color:#c4b5fd;margin:2px 0;">${escHtml(mp.status)}</div><div>${escHtml(mp.summary)}</div><div style="font-size:10.5px;color:#fde68a;margin-top:3px;">Caveat: ${escHtml(mp.caveat)}</div></div>` : "";
        }).join("")}</div>`);
    }

    if (n.owner_questions && n.owner_questions.length) {
      const qs = DATA.owner_questions.filter(q => n.owner_questions.includes(q.id));
      if (qs.length) {
        parts.push(`<div class="sec"><h4>Open Maintainer Questions</h4>
          ${qs.map(q => `<div class="oq-item"><strong>${escHtml(q.id)}</strong> <span class="mono" style="font-size:10px;color:#7dd3fc;">(${escHtml(q.status)})</span><div>${escHtml(q.summary)}</div></div>`).join("")}</div>`);
      }
    }

    if (n.defects && n.defects.length) {
      parts.push(`<div class="sec"><h4>Known Defects (${n.defects.length})</h4>
        ${n.defects.map(d => `<div class="defect-item">${escHtml(d)}</div>`).join("")}</div>`);
    }

    // Connections
    const inc = DATA.edges.filter(e => e.to === n.id && nodeById.has(e.from));
    const out = DATA.edges.filter(e => e.from === n.id && nodeById.has(e.to));
    if (inc.length || out.length) {
      let ch = "";
      if (inc.length) {
        ch += `<div style="margin-bottom:6px;"><span style="font-size:10.5px;color:#38bdf8;font-weight:700;">INCOMING (${inc.length}):</span><div class="chip-list" style="margin-top:4px;">` +
          inc.map(e => `<span class="chip" data-jump="${escHtml(e.from)}">← ${escHtml(nodeById.get(e.from).title)}</span>`).join("") + `</div></div>`;
      }
      if (out.length) {
        ch += `<div><span style="font-size:10.5px;color:#fbbf24;font-weight:700;">OUTGOING (${out.length}):</span><div class="chip-list" style="margin-top:4px;">` +
          out.map(e => `<span class="chip" data-jump="${escHtml(e.to)}">→ ${escHtml(nodeById.get(e.to).title)}</span>`).join("") + `</div></div>`;
      }
      parts.push(`<div class="sec"><h4>Arrows & Connections</h4>${ch}</div>`);
    }

    // Provenance: Files & Lanes
    if ((n.files && n.files.length) || (n.lanes && n.lanes.length)) {
      parts.push(`<div class="sec"><h4>Files & Source Lanes</h4>
        ${n.files && n.files.length ? `<div style="margin-bottom:6px;" class="chip-list">${n.files.map(f => `<span class="chip static">${escHtml(f)}</span>`).join("")}</div>` : ""}
        ${n.lanes && n.lanes.length ? `<div style="font-size:11px;color:var(--muted);">Lanes: <span class="mono">${escHtml(n.lanes.join(" · "))}</span></div>` : ""}</div>`);
    }

    body.innerHTML = parts.join("");
    body.querySelectorAll("[data-jump]").forEach(c => {
      c.addEventListener("click", () => {
        const tid = c.getAttribute("data-jump");
        if (nodeById.has(tid)) {
          selectNode(tid);
          focusNode(tid);
        }
      });
    });
  }

  function renderLeafHtml(lf) {
    const cands = lf.candidates.map(c => {
      const cls = c.status_bucket === "tested-best" ? "st-best" : c.status_bucket === "tested-ok" ? "st-ok" : c.status_bucket === "tested-bad" ? "st-bad" : c.status_bucket === "blocked" ? "st-blk" : "st-unt";
      const evStr = c.evidence ? String(c.evidence) : "";
      return `<div class="cand-row"><span class="pill ${cls}">${escHtml(c.status)}</span> <span class="mono">${escHtml(c.id)}</span>${evStr ? `<div style="color:var(--muted);font-size:10.5px;margin-top:2px;">${escHtml(evStr.slice(0, 220))}</div>` : ""}</div>`;
    }).join("");
    return `<div class="leaf-card"><div class="leaf-card-hdr">${escHtml(lf.id)}</div>${cands || "<div class='cand-row'>(no candidates)</div>"}</div>`;
  }

  function openLeafInspector(lf, tree) {
    inspector.classList.add("open");
    document.getElementById("insp-title").textContent = lf.id;
    document.getElementById("insp-badges").innerHTML =
      `<span class="pill st-ok">Decision Leaf</span>` +
      `<span class="pill" style="background:#142238;border-color:#2b4570;color:#93c5fd">${escHtml(tree.file)}</span>`;
    document.getElementById("insp-body").innerHTML =
      `<div class="sec"><h4>Ranked Candidates & Evidence (${lf.candidates.length})</h4>${renderLeafHtml(lf)}</div>` +
      `<div class="sec"><h4>Source Tree</h4><p class="mono">${escHtml(tree.file)} · lane ${escHtml(tree.lane || "-")}</p></div>`;
  }

  // Pan & Zoom
  function applyTransform() {
    viewport.setAttribute("transform", `translate(${state.tx.toFixed(1)}, ${state.ty.toFixed(1)}) scale(${state.scale.toFixed(4)})`);
    document.getElementById("zoom-pct").textContent = Math.round(state.scale * 100) + "%";
  }

  function fitOverview() {
    const rect = canvasWrap.getBoundingClientRect();
    const cw = DATA.canvas.width + 24;
    const ch = DATA.canvas.height + 24;
    const s = Math.min(rect.width / cw, rect.height / ch);
    state.scale = Math.max(0.35, Math.min(1.6, s));
    state.tx = (rect.width - DATA.canvas.width * state.scale) / 2;
    state.ty = (rect.height - DATA.canvas.height * state.scale) / 2;
    applyTransform();
  }

  function focusNode(id) {
    const n = nodeById.get(id);
    if (!n) return;
    const rect = canvasWrap.getBoundingClientRect();
    const targetScale = Math.max(state.scale, 1.05);
    state.scale = Math.min(2.2, targetScale);
    state.tx = rect.width / 2 - (n.x + n.w / 2) * state.scale;
    state.ty = rect.height / 2 - (n.y + n.h / 2) * state.scale;
    applyTransform();
  }

  let dragging = false, dragX = 0, dragY = 0;
  canvasWrap.addEventListener("mousedown", ev => {
    if (ev.button !== 0) return;
    dragging = true; dragX = ev.clientX; dragY = ev.clientY;
    canvasWrap.classList.add("panning");
  });
  window.addEventListener("mousemove", ev => {
    if (!dragging) return;
    state.tx += ev.clientX - dragX;
    state.ty += ev.clientY - dragY;
    dragX = ev.clientX; dragY = ev.clientY;
    applyTransform();
  });
  window.addEventListener("mouseup", () => {
    dragging = false; canvasWrap.classList.remove("panning");
  });
  canvasWrap.addEventListener("wheel", ev => {
    ev.preventDefault();
    const rect = canvasWrap.getBoundingClientRect();
    const mx = ev.clientX - rect.left;
    const my = ev.clientY - rect.top;
    const factor = ev.deltaY < 0 ? 1.12 : 1 / 1.12;
    const ns = Math.max(0.32, Math.min(3.5, state.scale * factor));
    state.tx = mx - (mx - state.tx) * (ns / state.scale);
    state.ty = my - (my - state.ty) * (ns / state.scale);
    state.scale = ns;
    applyTransform();
  }, { passive: false });

  svg.addEventListener("click", () => {
    state.selectedId = null;
    inspector.classList.remove("open");
    applyHighlights();
  });

  // Toolbar controls
  const layerToggles = document.getElementById("layer-toggles");
  for (const lyr of DATA.layers) {
    const b = document.createElement("button");
    b.className = "btn layer-btn active";
    b.innerHTML = `<span class="dot" style="background:${lyr.color}"></span>${escHtml(lyr.name)}`;
    b.title = lyr.description;
    b.addEventListener("click", () => {
      state.layers[lyr.id] = !state.layers[lyr.id];
      b.classList.toggle("active", state.layers[lyr.id]);
      renderAll();
    });
    layerToggles.appendChild(b);
  }

  const pathSelect = document.getElementById("path-select");
  for (const p of DATA.path_presets) {
    const opt = document.createElement("option");
    opt.value = p.id;
    opt.textContent = `${p.asset_class} · ${p.budget_band}`;
    pathSelect.appendChild(opt);
  }
  function setPathMode(pid) {
    state.activePathId = pid;
    pathSelect.value = pid;
    const banner = document.getElementById("path-banner");
    if (!pid) {
      banner.style.display = "none";
    } else {
      const p = DATA.path_presets.find(x => x.id === pid);
      if (p) {
        document.getElementById("path-banner-title").textContent = `Active Route: ${p.asset_class} (${p.budget_band})`;
        document.getElementById("path-banner-steps").innerHTML = p.trace.map(s => `<li>${escHtml(s)}</li>`).join("");
        banner.style.display = "block";
      }
    }
    applyHighlights();
  }
  pathSelect.addEventListener("change", () => setPathMode(pathSelect.value));
  document.getElementById("path-clear-btn").addEventListener("click", () => setPathMode(""));

  const btnExpand = document.getElementById("btn-expand-trees");
  btnExpand.textContent = `Tree Leaves (${DATA.tree_leaves.length}) +`;
  btnExpand.addEventListener("click", () => {
    state.expandFullTrees = !state.expandFullTrees;
    btnExpand.classList.toggle("active", state.expandFullTrees);
    btnExpand.textContent = `Tree Leaves (${DATA.tree_leaves.length}) ${state.expandFullTrees ? "−" : "+"}`;
    renderAll();
    if (state.expandFullTrees) {
      const rect = canvasWrap.getBoundingClientRect();
      state.scale = Math.max(0.68, state.scale);
      state.tx = (rect.width - DATA.canvas.width * state.scale) / 2;
      state.ty = rect.height * 0.08 - DATA.canvas.height * state.scale;
      applyTransform();
    } else {
      fitOverview();
    }
  });

  document.getElementById("btn-fit").addEventListener("click", fitOverview);
  document.getElementById("btn-zin").addEventListener("click", () => {
    state.scale = Math.min(3.5, state.scale * 1.18);
    applyTransform();
  });
  document.getElementById("btn-zout").addEventListener("click", () => {
    state.scale = Math.max(0.32, state.scale / 1.18);
    applyTransform();
  });
  document.getElementById("insp-close").addEventListener("click", () => {
    state.selectedId = null;
    inspector.classList.remove("open");
    applyHighlights();
  });

  // Search
  const searchInput = document.getElementById("search-input");
  const searchResults = document.getElementById("search-results");
  const searchIndex = [];
  DATA.nodes.forEach(n => {
    const hay = [
      n.id, n.title, n.subtitle, n.description,
      (n.files || []).join(" "), (n.lanes || []).join(" "),
      (n.evidence || []).join(" "), (n.defects || []).join(" "),
      (n.maths || []).join(" "),
      (n.templates || []).map(t => `${t.id} ${t.licence} ${t.source}`).join(" "),
      (n.routing_v0_rules || []).join(" "),
      (n.owner_quotes || []).map(q => q.text).join(" ")
    ].join(" ").toLowerCase();
    searchIndex.push({ kind: n.layer, id: n.id, title: n.title, sub: n.subtitle || n.description || "", hay, type: "node" });
  });
  DATA.tree_leaves.forEach(lf => {
    const cands = lf.candidates.map(c => `${c.id} ${c.status} ${c.evidence}`).join(" ");
    searchIndex.push({ kind: "leaf", id: lf.id, title: lf.id, sub: cands, hay: (lf.id + " " + cands).toLowerCase(), type: "leaf", leaf: lf });
  });

  function runSearch(q) {
    const term = q.trim().toLowerCase();
    if (!term) { searchResults.style.display = "none"; return; }
    const hits = searchIndex.filter(x => x.hay.includes(term)).slice(0, 18);
    if (!hits.length) {
      searchResults.innerHTML = `<div class="sr-item"><span class="sr-sub">No matches for "${escHtml(q)}"</span></div>`;
    } else {
      searchResults.innerHTML = hits.map((h, i) =>
        `<div class="sr-item" data-sidx="${i}"><div><div class="sr-title">${escHtml(h.title)}</div><div class="sr-sub">${escHtml(h.sub.slice(0, 110))}</div></div><span class="sr-tag">${escHtml(h.kind)}</span></div>`
      ).join("");
      searchResults.querySelectorAll(".sr-item").forEach(row => {
        row.addEventListener("click", () => {
          const hit = hits[Number(row.getAttribute("data-sidx"))];
          searchResults.style.display = "none";
          searchInput.value = "";
          if (hit.type === "node") {
            selectNode(hit.id);
            focusNode(hit.id);
          } else {
            const tree = DATA.decision_trees.find(t => t.id === hit.leaf.tree) || { file: "recipes/tree", lane: "" };
            openLeafInspector(hit.leaf, tree);
          }
        });
      });
    }
    searchResults.style.display = "block";
  }
  searchInput.addEventListener("input", () => runSearch(searchInput.value));
  document.addEventListener("click", ev => {
    if (!ev.target.closest("#search-wrap") && !ev.target.closest("#search-results")) {
      searchResults.style.display = "none";
    }
  });
  window.addEventListener("keydown", ev => {
    if (ev.key === "/" && document.activeElement !== searchInput) {
      ev.preventDefault(); searchInput.focus();
    } else if (ev.key === "Escape") {
      searchResults.style.display = "none";
      state.selectedId = null;
      inspector.classList.remove("open");
      applyHighlights();
    }
  });

  // Legend & Footer (explicit lifecycle order)
  const legStates = document.getElementById("legend-states");
  const stateOrder = ["main-rust", "main-spike", "on-branch", "running", "planned", "idea", "parked"];
  for (const k of stateOrder) {
    const s = DATA.states[k];
    if (!s) continue;
    const sp = document.createElement("span");
    sp.className = "leg-item";
    const bs = s.dash ? "dashed" : "solid";
    sp.innerHTML = `<span class="swatch" style="background:${s.fill};border-color:${s.stroke};border-style:${bs};"></span>${escHtml(s.label)}`;
    legStates.appendChild(sp);
  }
  const shaSuffix = DATA.generated_from_main ? ` ${DATA.generated_from_main}` : "";
  document.getElementById("foot-meta").textContent =
    `generated from main${shaSuffix} · ${DATA.nodes.length} boxes · ${DATA.edges.length} arrows · ${DATA.tree_leaves.length} tree leaves · offline`;

  // Init + URL hash support (#select=node_id & #path=preset_id)
  renderAll();
  fitOverview();
  window.addEventListener("resize", () => {
    if (!state.expandFullTrees) fitOverview();
  });

  function applyHash() {
    const h = window.location.hash.replace(/^#/, "");
    if (!h) return;
    const params = new URLSearchParams(h);
    const sel = params.get("select");
    const pathId = params.get("path");
    const exp = params.get("expand");
    if (pathId) setPathMode(pathId);
    if (sel && nodeById.has(sel)) {
      selectNode(sel);
      requestAnimationFrame(() => { if (!state.expandFullTrees) fitOverview(); });
    }
    if (exp === "trees" && !state.expandFullTrees) {
      requestAnimationFrame(() => btnExpand.click());
    }
  }
  applyHash();
  window.addEventListener("hashchange", applyHash);
})();
</script>
</body>
</html>
"""


def render_html(data: dict[str, Any]) -> str:
    """Render the single self-contained HTML file deterministically."""
    # Embed slimmed data (omit redundant cli_*_raw blobs to keep HTML compact & fast)
    embedded = {k: v for k, v in data.items() if k not in ("cli_modules_raw", "cli_recipes_raw")}
    json_blob = json.dumps(embedded, separators=(",", ":"), sort_keys=True)
    # Prevent </script> sequence inside JSON string literals
    json_blob = json_blob.replace("</", "<\\/")
    sha = data.get("generated_from_main")
    sha_badge = f"main {html.escape(str(sha))}" if sha else "main"
    out = (
        HTML_TEMPLATE
        .replace("__TITLE__", html.escape(data["meta"]["title"]))
        .replace("__SHA_BADGE__", sha_badge)
        .replace("__LEAF_COUNT__", str(len(data["tree_leaves"])))
        .replace("__MAP_DATA_JSON__", json_blob)
    )
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Build docs/map/map_data.json and docs/map/fymesher_map.html")
    ap.add_argument("--curated", type=Path, default=DEFAULT_CURATED)
    ap.add_argument("--data-out", type=Path, default=DEFAULT_DATA_OUT)
    ap.add_argument("--html-out", type=Path, default=DEFAULT_HTML_OUT)
    ap.add_argument("--cli-bin", type=str, default=None, help="Path to fymesher CLI binary (defaults to $FYMESHER_BIN)")
    ap.add_argument("--modules-json", type=Path, default=None, help="Pre-dumped `fymesher modules --json`")
    ap.add_argument("--recipes-json", type=Path, default=None, help="Pre-dumped `fymesher recipes --json`")
    ap.add_argument(
        "--git-sha",
        type=str,
        default=None,
        help="Embed/override short git SHA (default: omitted for tracked docs/map outputs, detected for other output paths)",
    )
    ap.add_argument("--check", action="store_true", help="Exit 1 if committed map_data.json or fymesher_map.html differ")
    args = ap.parse_args(argv)

    cli_bin = resolve_cli_bin(args.cli_bin, REPO)
    is_tracked_default = (
        args.data_out.resolve() == DEFAULT_DATA_OUT.resolve()
        and args.html_out.resolve() == DEFAULT_HTML_OUT.resolve()
    )
    embed_git_sha = (args.git_sha is not None) or (not is_tracked_default)
    data = collect_map_data(
        REPO,
        args.curated,
        cli_bin=cli_bin,
        modules_json=args.modules_json,
        recipes_json=args.recipes_json,
        git_sha=args.git_sha,
        embed_git_sha=embed_git_sha,
    )
    data_text = json.dumps(data, indent=2, sort_keys=True) + "\n"
    html_text = render_html(data)

    validate_no_leaks(data_text, "map_data.json")
    validate_no_leaks(html_text, "fymesher_map.html")

    if len(html_text.encode("utf-8")) >= 1_500_000:
        raise ValueError(f"fymesher_map.html exceeds 1.5 MB cap: {len(html_text.encode('utf-8'))} bytes")

    if args.check:
        ok = True
        for path, expected in ((args.data_out, data_text), (args.html_out, html_text)):
            if not path.is_file() or path.read_text(encoding="utf-8") != expected:
                print(f"build_map: {path} is stale", file=sys.stderr)
                ok = False
        return 0 if ok else 1

    args.data_out.parent.mkdir(parents=True, exist_ok=True)
    args.html_out.parent.mkdir(parents=True, exist_ok=True)
    args.data_out.write_text(data_text, encoding="utf-8")
    args.html_out.write_text(html_text, encoding="utf-8")

    sha_label = f"main={data['generated_from_main']}" if data.get("generated_from_main") else "tracked"
    print(
        f"build_map: wrote {args.data_out} ({len(data_text):,} B) and {args.html_out} ({len(html_text):,} B) "
        f"[{sha_label}, "
        f"nodes={len(data['nodes'])}, edges={len(data['edges'])}, leaves={len(data['tree_leaves'])}]"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
