#!/usr/bin/env python3
"""Benchmark harness runner: arms x items x budgets from a manifest (ROUTER_v02 §5.1, FYM-L2b).

Runs every arm and scorer sequentially under `/usr/bin/time -v`, `timeout`, and `prlimit --as`.
Supported arms:
  - `qem`: legacy `fymesher decimate`
  - `vclust`: QEM vertex clustering baseline (`scripts/bench/baselines/vclust.py`, Rossignac & Borrel 1993, FROM MEMORY)
  - `vc_ours`: voxel + QEM ladder (`fymesher voxel`)
  - `builtin:<recipe>`: any `fymesher run builtin:<recipe>` arm by name

A failed arm always yields a row with a status and never crashes the run.
Every output path is validated through `scripts/bench/_safety.py` (never writes inside a git tree,
the home directory, `/`, `/run/media`, `/media`, `/mnt` (except FYMESHER_ALLOWED_DRIVES), or the input dataset directory).
"""
from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
from pathlib import Path
from typing import Any, Sequence

BENCH_DIR = Path(__file__).resolve().parent
if str(BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(BENCH_DIR))

from _safety import UnsafeDest, check_output_dir, check_output_file, fresh, safe_file  # noqa: E402
from baselines.arms import (  # noqa: E402
    DEFAULT_MEM_BYTES,
    DEFAULT_TIMEOUT_S,
    WRITTEN_RCS,
    install_sigterm_handler,
    python_version_error,
    run_arm,
    sanitize_segment,
)
import score as score_mod  # noqa: E402

DEFAULT_ARMS = ("qem", "vclust", "vc_ours")
DEFAULT_BUDGETS = (100, 500, 2000, 5000)

# ROUTER_v02 §5.4: the registered unregularised counterpart ("the same recipe without the regulariser") of each arm.
# `design` / `generated-no-truth` rows of a listed arm are paired with it; an arm with no regulariser is its own
# counterpart. An arm that is not listed here is never paired, so it cannot pass the guard.
UNREG_ARM_BY_ARM = {
    "qem": "qem",
    "builtin:decimate": "builtin:decimate",
    "builtin:decimate-vis": "builtin:decimate",
}
# The L14 calibration (ROUTER_v02 §5.6). This harness only reads it; there is deliberately no command-line override.
CALIBRATION_PATH = BENCH_DIR / "gen" / "degrader_calibration.json"
CALIBRATION_SCHEMA = "fymesher.degrader_calibration/1"


def _split_csv_args(values: Sequence[str] | None) -> list[str]:
    out: list[str] = []
    for v in values or ():
        for tok in str(v).split(","):
            t = tok.strip()
            if t:
                out.append(t)
    return out


def _resolve_rel(base: Path, raw: str | None) -> Path | None:
    if not raw:
        return None
    p = Path(raw)
    if p.is_absolute():
        return p
    return base / p


def _cli_version(fymesher_bin: str) -> str:
    try:
        r = subprocess.run([fymesher_bin, "--version"], capture_output=True, text=True, timeout=15)
        if r.returncode == 0:
            return r.stdout.strip()
    except OSError:
        pass
    return ""


def _infer_calibrated(doc: dict[str, Any], item: dict[str, Any], log_path: Path | None, truth: str) -> bool | None:
    if truth not in ("design", "generated-no-truth"):
        return None
    if isinstance(item.get("degrader_calibrated"), bool):
        return item["degrader_calibrated"]
    cal_str = str(doc.get("degrader_calibration") or "")
    if "UNCALIBRATED" in cal_str.upper():
        return False
    if log_path is not None and log_path.is_file():
        try:
            ldoc = json.loads(log_path.read_text(encoding="utf-8"))
            if "UNCALIBRATED" in str(ldoc.get("calibration") or "").upper():
                return False
            if ldoc.get("degrader_calibrated") is True:
                return True
        except (OSError, ValueError):
            pass
    return False


def read_calibration(path: Path) -> float | None:
    """The L14 P95 jitter as a fraction of `d`, or None when the file is missing or not exactly usable."""
    try:
        doc = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(doc, dict) or doc.get("schema") != CALIBRATION_SCHEMA:
        return None
    val = doc.get("jitter_p95_rel_d")
    if isinstance(val, bool) or not isinstance(val, (int, float)) or not 0.0 <= val <= sys.float_info.max:
        return None
    return float(val)


def _guard_delta_inj(item: dict[str, Any], calibrated: float | None) -> float | None:
    """The delta of a guard item: the calibrated value. On a `design` item with a degrader log, the log's bound can
    only tighten it (§5.4), and an unreadable log gives no delta at all."""
    if calibrated is None or item["truth"] != "design" or not item["log"]:
        return calibrated
    bound = score_mod.read_delta_inj(item["log"])
    return None if bound is None else min(calibrated, bound)


def load_manifest_items(manifest_path: Path, data_dir: Path | None = None) -> tuple[str, list[dict[str, Any]]]:
    """Load items from a synthetic v3 manifest, models.json, or custom bench manifest."""
    doc = json.loads(manifest_path.read_text(encoding="utf-8"))
    base = (data_dir or manifest_path.parent).expanduser().resolve()
    set_name = str(doc.get("set") or manifest_path.stem)

    if "items" in doc:
        raw_items = list(doc["items"])
        clean_by_shape: dict[str, Path] = {}
        for it in raw_items:
            sid = str(it.get("shape_id") or "")
            lbl = it.get("labels")
            prov = lbl.get("provenance") if isinstance(lbl, dict) else it.get("provenance")
            if sid and prov == "synthetic-clean" and it.get("mesh"):
                p = _resolve_rel(base, it["mesh"])
                if p is not None:
                    clean_by_shape[sid] = p

        items: list[dict[str, Any]] = []
        for it in raw_items:
            item_id = str(it["id"])
            shape_id = str(it.get("shape_id") or item_id)
            lbl = it.get("labels")
            if isinstance(lbl, dict):
                classes = list(lbl.get("classes") or [])
                prov = str(lbl.get("provenance") or "unknown")
            elif isinstance(lbl, list):
                classes = [str(x) for x in lbl]
                prov = str(it.get("provenance") or "unknown")
            else:
                classes = list(it.get("classes") or [])
                prov = str(it.get("provenance") or "unknown")

            mesh_path = _resolve_rel(base, it.get("mesh"))
            log_path = _resolve_rel(base, it.get("log"))

            raw_design = it.get("design_mesh") if isinstance(it.get("design_mesh"), str) else (
                it.get("design") if isinstance(it.get("design"), str) else None
            )
            explicit_design = _resolve_rel(base, raw_design)
            explicit_truth = it.get("truth")
            if explicit_truth in ("input", "design", "generated-no-truth", "pro-lod"):
                truth_type = str(explicit_truth)
                design_path = explicit_design
            elif prov == "synthetic-generated-like" or log_path is not None:
                design_path = explicit_design or clean_by_shape.get(shape_id)
                if design_path is None:
                    cand_clean = base / "meshes" / f"{shape_id}__clean.glb"
                    if cand_clean.is_file():
                        design_path = cand_clean
                truth_type = "design" if (design_path is not None and design_path.is_file()) else "generated-no-truth"
            else:
                truth_type = "input"
                design_path = None

            cal = _infer_calibrated(doc, it, log_path, truth_type)
            items.append(
                {
                    "set": set_name,
                    "id": item_id,
                    "shape_id": shape_id,
                    "classes": classes,
                    "labels": ";".join(sorted(classes)),
                    "provenance": prov,
                    "truth": truth_type,
                    "reference": str(mesh_path) if mesh_path is not None else "",
                    "design": str(design_path) if design_path is not None else None,
                    "log": str(log_path) if log_path is not None else None,
                    "degrader_calibrated": cal,
                }
            )
        return set_name, items

    if "models" in doc:
        items = []
        for m in doc["models"]:
            item_id = str(m["id"])
            classes = list(m.get("classes") or [])
            rel_mesh = m.get("load_path")
            if not rel_mesh:
                if m.get("convert") == "ply_to_obj":
                    rel_mesh = f"converted/{item_id}.obj"
                elif m.get("file_name"):
                    rel_mesh = f"raw/{item_id}/{m['file_name']}"
                else:
                    rel_mesh = f"raw/{item_id}/{item_id}.glb"
            mesh_path = _resolve_rel(base, rel_mesh)
            prov = "generated" if "double-shell-generated" in classes else "public"
            truth_type = "generated-no-truth" if prov == "generated" else "input"
            items.append(
                {
                    "set": set_name,
                    "id": item_id,
                    "shape_id": item_id,
                    "classes": classes,
                    "labels": ";".join(sorted(classes)),
                    "provenance": prov,
                    "truth": truth_type,
                    "reference": str(mesh_path) if mesh_path is not None else "",
                    "design": None,
                    "log": None,
                    "degrader_calibrated": False if truth_type == "generated-no-truth" else None,
                }
            )
        return set_name, items

    raise ValueError(f"{manifest_path}: manifest must contain an 'items' or 'models' list")


def select_items(
    items: Sequence[dict[str, Any]],
    *,
    item_ids: Sequence[str] | None = None,
    cls: str | None = None,
    max_items: int | None = None,
) -> list[dict[str, Any]]:
    sel = list(items)
    if item_ids:
        want = set(item_ids)
        sel = [it for it in sel if it["id"] in want or it["shape_id"] in want]
    if cls:
        sel = [it for it in sel if cls in it["classes"]]
    if max_items is not None:
        sel = sel[: max(0, int(max_items))]
    return sel


def _check_not_inside_data_dir(out_root: Path, data_dir: Path) -> None:
    if out_root == data_dir or out_root.is_relative_to(data_dir):
        raise UnsafeDest(f"unsafe --out {out_root}: lies inside the read-only dataset directory {data_dir}")


def run_benchmark(
    manifest_path: Path,
    out_dir: Path,
    *,
    data_dir: Path | None = None,
    arms: Sequence[str] = DEFAULT_ARMS,
    budgets: Sequence[int] = DEFAULT_BUDGETS,
    item_ids: Sequence[str] | None = None,
    cls: str | None = None,
    max_items: int | None = None,
    fymesher_bin: str = "fymesher",
    python_bin: str | None = None,
    timeout_s: int = DEFAULT_TIMEOUT_S,
    mem_bytes: int = DEFAULT_MEM_BYTES,
    samples: int = 200_000,
    seed: int = 1,
    do_score: bool = True,
    csv_out: Path | None = None,
    calibration_path: Path | None = None,
) -> tuple[Path, Path | None, list[dict[str, Any]]]:
    """Execute arms x items x budgets sequentially and optionally score into CSV.

    Returns `(run_manifest_path, csv_path_or_none, scored_or_raw_entries)`.
    """
    out_root = check_output_dir(out_dir, "--out")
    manifest_resolved = score_mod._resolve_path(manifest_path, "--manifest")
    resolved_data = score_mod._resolve_path(
        data_dir or manifest_path.parent,
        "--data-dir" if data_dir is not None else "--manifest",
    )
    _check_not_inside_data_dir(out_root, resolved_data)
    outputs_entry = out_root / "outputs"
    if outputs_entry.is_symlink() or outputs_entry.exists():
        safe_file(out_root, "outputs")
        if not outputs_entry.is_dir():
            raise UnsafeDest(f"unsafe --out {outputs_entry}: expected a directory, found a file")

    # Refuse planted links and protected-path collisions BEFORE loading or unlinking anything.
    manifest_target = safe_file(out_root, "run_manifest.json")
    manifest_partial = safe_file(out_root, "run_manifest.json.partial")
    csv_what = "--csv" if csv_out is not None else "--out"
    csv_target = score_mod._csv_target(
        csv_out if csv_out is not None else out_root / "scores.csv", out_root, what=csv_what
    )
    csv_partial = score_mod._partial_of(csv_target, out_root, what=csv_what)
    for p in (csv_target, csv_partial):
        score_mod._check_csv_not_protected(
            p,
            what=csv_what,
            out_root=out_root,
            data_dir=resolved_data,
            input_manifest=manifest_resolved,
        )

    arm_list = list(arms)
    budget_list = [int(b) for b in budgets]
    if not arm_list:
        raise ValueError("at least one arm is required")
    if not budget_list:
        raise ValueError("at least one budget is required")

    set_name, all_items = load_manifest_items(manifest_path, data_dir=resolved_data)
    items = select_items(all_items, item_ids=item_ids, cls=cls, max_items=max_items)

    protected_files = score_mod._entry_protected_paths(all_items)
    for p in (csv_target, csv_partial):
        score_mod._check_csv_not_protected(
            p,
            what=csv_what,
            out_root=out_root,
            data_dir=resolved_data,
            input_manifest=manifest_resolved,
            protected_files=protected_files,
        )

    # Drop previous harness-written results only after every check passes (never unlink an unrelated file).
    score_mod._check_replaceable_manifest(manifest_target, "--out")
    score_mod._check_replaceable_manifest(manifest_partial, "--out")
    score_mod._check_replaceable_csv(csv_target, csv_what)
    score_mod._check_replaceable_csv(csv_partial, csv_what)
    for stale in (manifest_target, manifest_partial, csv_target, csv_partial):
        if stale.exists():
            stale.unlink()

    out_root.mkdir(parents=True, exist_ok=True)
    cli_ver = _cli_version(fymesher_bin)
    entries: list[dict[str, Any]] = []

    cal_path = Path(calibration_path) if calibration_path is not None else CALIBRATION_PATH
    calibrated = read_calibration(cal_path)
    unreg_by_arm: dict[str, str] = {}
    ref_arms: list[str] = []  # reference arms run only for guard items, on top of the requested ones
    if any(it["truth"] in score_mod.GUARD_TRUTHS for it in items):
        unreg_by_arm = {a: UNREG_ARM_BY_ARM[a] for a in arm_list if a in UNREG_ARM_BY_ARM}
        ref_arms = [u for u in dict.fromkeys(unreg_by_arm.values()) if u not in arm_list]
        unreg_by_arm.update({u: UNREG_ARM_BY_ARM[u] for u in ref_arms})  # their rows are guard rows too
        unpaired = [a for a in arm_list if a not in unreg_by_arm and a not in score_mod.UV_ARMS]
        if unpaired:
            print(f"run: no registered unregularised arm for {', '.join(unpaired)}: "
                  "its design / generated-no-truth rows cannot pass the deviation guard", file=sys.stderr)
        if calibrated is None:
            print(f"run: no usable L14 calibration at {cal_path}: "
                  "design / generated-no-truth rows cannot pass the deviation guard", file=sys.stderr)

    for it in items:
        ref_path = Path(it["reference"])
        guarded = it["truth"] in score_mod.GUARD_TRUTHS
        delta_inj = _guard_delta_inj(it, calibrated) if guarded else None
        for arm in arm_list + ref_arms if guarded else arm_list:
            for budget in (0,) if arm in score_mod.UV_ARMS else budget_list:  # UV arms have no budget
                work_rel = ("outputs", sanitize_segment(it["id"]), sanitize_segment(arm), f"b{budget}")
                if not ref_path.is_file():
                    arm_res = {
                        "arm": arm,
                        "rc": 2,
                        "status": "missing_reference",
                        "candidate": None,
                        "run_json": None,
                        "wall_s": float("nan"),
                        "peak_kb": None,
                        "module_version": "",
                        "error": f"input mesh not found: {ref_path}",
                    }
                else:
                    arm_res = run_arm(
                        arm,
                        ref_path,
                        budget,
                        out_root,
                        work_rel,
                        fymesher_bin=fymesher_bin,
                        python_bin=python_bin,
                        timeout_s=timeout_s,
                        mem_bytes=mem_bytes,
                    )
                entry = {
                    "set": set_name,
                    "item": it["id"],
                    "shape_id": it["shape_id"],
                    "labels": it["labels"],
                    "provenance": it["provenance"],
                    "truth": it["truth"],
                    "budget": budget,
                    "arm": arm,
                    "module_version": arm_res["module_version"],
                    "rc": arm_res["rc"],
                    "status": arm_res["status"],
                    "reference": str(ref_path),
                    "design": it["design"],
                    "candidate": arm_res["candidate"],
                    "run_json": arm_res["run_json"],
                    "degrader_calibrated": it["degrader_calibrated"],
                    "wall_s": arm_res["wall_s"],
                    "peak_kb": arm_res["peak_kb"],
                    "error": arm_res["error"],
                    "work_rel": list(work_rel),
                }
                if it["truth"] == "generated-no-truth" or (guarded and calibrated is None):
                    entry["degrader_calibrated"] = calibrated is not None  # never the manifest's claim alone
                if delta_inj is not None:
                    entry["delta_inj"] = delta_inj
                entries.append(entry)

    run_manifest_path = safe_file(out_root, "run_manifest.json")
    manifest_doc = {
        "schema": score_mod.RUN_MANIFEST_SCHEMA,
        "set": set_name,
        "manifest": str(manifest_resolved),
        "data_dir": str(resolved_data),
        "arms": arm_list + ref_arms,
        "unreg_by_arm": unreg_by_arm,
        "budgets": budget_list,
        "cli_version": cli_ver,
        "entries": entries,
    }
    partial = safe_file(out_root, "run_manifest.json.partial")
    try:
        fresh(partial).write_text(json.dumps(manifest_doc, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        os.replace(partial, fresh(run_manifest_path))
    except BaseException:
        if partial != run_manifest_path and (partial.is_symlink() or partial.is_file()):
            partial.unlink(missing_ok=True)
        raise

    if not do_score:
        return run_manifest_path, None, entries

    written_csv, rows = score_mod.score_run_dir(
        out_root,
        fymesher_bin=fymesher_bin,
        csv_out=csv_out,
        samples=samples,
        seed=seed,
        timeout_s=timeout_s,
        mem_bytes=mem_bytes,
    )
    return run_manifest_path, written_csv, rows


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Run benchmark arms x items x budgets sequentially and score to CSV.")
    ap.add_argument("--manifest", type=Path, required=True, help="manifest JSON (synthetic_v3, models.json, or custom)")
    ap.add_argument("--data-dir", type=Path, default=None, help="base directory for relative mesh paths (default: manifest dir)")
    ap.add_argument("--out", type=Path, required=True, help="output directory (checked by _safety.py)")
    ap.add_argument("--arms", nargs="+", default=list(DEFAULT_ARMS), help="arm names (space or comma separated)")
    ap.add_argument("--budgets", nargs="+", default=[str(b) for b in DEFAULT_BUDGETS], help="triangle budgets")
    ap.add_argument("--items", nargs="+", default=None, help="filter to these item or shape ids")
    ap.add_argument("--class", dest="cls", default=None, help="filter to items carrying this class label")
    ap.add_argument("--max-items", type=int, default=None, help="at most N items in manifest order")
    ap.add_argument("--bin", dest="fymesher_bin", default=os.environ.get("FYMESHER_BIN", "fymesher"))
    ap.add_argument("--python", dest="python_bin", default=sys.executable)
    ap.add_argument("--timeout", type=int, default=DEFAULT_TIMEOUT_S)
    ap.add_argument("--mem-bytes", type=int, default=DEFAULT_MEM_BYTES)
    ap.add_argument("--samples", type=int, default=200_000, help="bench-score samples per direction")
    ap.add_argument("--seed", type=int, default=1, help="bench-score sample seed")
    ap.add_argument("--no-score", action="store_true", help="run arms only without calling score.py")
    ap.add_argument("--csv", type=Path, default=None, help="CSV output path (default: <out>/scores.csv)")
    args = ap.parse_args(argv)
    too_old = python_version_error("run")
    if too_old:
        print(too_old, file=sys.stderr)
        return 2

    arms = _split_csv_args(args.arms)
    try:
        budgets = [int(x) for x in _split_csv_args(args.budgets)]
    except ValueError as e:
        print(f"run: invalid --budgets: {e}", file=sys.stderr)
        return 2
    item_ids = _split_csv_args(args.items) if args.items else None

    prev_sigterm = signal.getsignal(signal.SIGTERM)
    install_sigterm_handler()
    try:
        run_manifest_path, written_csv, rows = run_benchmark(
            args.manifest,
            args.out,
            data_dir=args.data_dir,
            arms=arms,
            budgets=budgets,
            item_ids=item_ids,
            cls=args.cls,
            max_items=args.max_items,
            fymesher_bin=args.fymesher_bin,
            python_bin=args.python_bin,
            timeout_s=args.timeout,
            mem_bytes=args.mem_bytes,
            samples=args.samples,
            seed=args.seed,
            do_score=not args.no_score,
            csv_out=args.csv,
        )
    except (UnsafeDest, OSError, ValueError) as e:
        print("run: " + " ".join(str(e).split()), file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("run: interrupted; partial outputs only, no run_manifest.json / CSV written", file=sys.stderr)
        return 130
    finally:
        signal.signal(signal.SIGTERM, prev_sigterm)

    ok = sum(1 for r in rows if r.get("rc") in WRITTEN_RCS and r.get("status") == "ok")
    dest_msg = str(written_csv) if written_csv is not None else str(run_manifest_path)
    print(f"run: {len(rows)} rows ({ok} ok) -> {dest_msg}", file=sys.stderr)
    if written_csv is not None:
        lines = score_mod.class_summary_lines(rows, arms=arms)
        for line in lines or ["class verdict: no candidate arm (every arm is a baseline)"]:
            print(f"run: {line}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
