#!/usr/bin/env python3
"""FYM-INT301: re-measure stored router cells with TODAY'S binary, one checkpoint file per finished cell.

    refresh_cells.py --cells scripts/router/data/cells_v1.json --out scripts/router/data/cells_v1.json \
        --overlay-in blender_rows_rescored_v1.json --overlay-out blender_rows_rescored_v1.json \
        --ckpt DIR/v1 --work DIR/work --fymesher BIN --seconds scripts/router/data/arm_seconds_v1_v2.json --set v1
    refresh_cells.py --models scripts/router/data/models_v3.json --out scripts/router/data/cells_v3_heldout.json ...

Every arm of every cell is run and scored again (arm lists unchanged); properties, the input self-score and the
`diagnose` signals the live guards read are stored with it, so a replay never mixes old and new measurements. Blender
arms stored `ok` are regenerated and re-scored; other Blender rows (timeout, not applicable, arm error) are kept.
With --overlay-in (set v1) the Blender rows in the cells file are history: the new rows go to --overlay-out only.
A finished cell is written to CKPT/<model>@<budget>.json and is not measured again: an interrupted run resumes.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Mapping

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evaluate  # noqa: E402
import fit_tree  # noqa: E402
import route  # noqa: E402

BL_NEW = ("bl_collapse", "bl_planar", "bl_voxel")


def write_json(path: Path, doc: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(doc, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    tmp.replace(path)


def empty_row(status: str) -> dict[str, Any]:
    row: dict[str, Any] = {k: None for k in route.SCORE_COLS}
    row["status"] = status
    return row


def measure_cell(cell: Mapping[str, Any], mesh: Path, backend: Any, work: Path, *, keep_stored_bl: bool = True
                 ) -> tuple[dict[str, Any], dict[str, float]]:
    """(cell with every arm measured again, {arm: run + score seconds}). `cell` carries model, budget and `arms`
    (arm -> stored row, or None for a new cell)."""
    b = int(cell["budget"])
    props, selfrow, _ = backend.measure(mesh, b)
    keep = lambda s: {k: s.get(k) for k in evaluate.LAYERS_STORED}
    sig, _ = backend.measure_layers(mesh)
    if sig.get("errors"):
        raise RuntimeError(f"diagnose failed on {mesh.name}: {sig['errors']}")
    inner = isinstance(sig.get("inner_parts"), int) and sig["inner_parts"] >= 1
    arms: dict[str, Any] = {}
    seconds: dict[str, float] = {}
    for i, arm in enumerate(sorted(cell["arms"])):
        old = cell["arms"][arm]
        if arm.startswith("bl_") and keep_stored_bl and old is not None and old.get("status") != "ok":
            arms[arm] = dict(old)
            continue
        name = f"a{i:02d}"
        res = backend.run(arm, mesh, b, name)
        score_s = 0.0
        if res.get("rc") in (0, 4) and res.get("candidate"):
            row, score_s, _ = backend.score(mesh, Path(res["candidate"]), f"s{i:02d}")
            row = dict(row)
            if inner and not arm.startswith("bl_") and row.get("status") == "ok":
                out, _ = backend.measure_layers(Path(res["candidate"]))
                if out.get("errors"):
                    row["guard_data_missing"] = f"diagnose failed: {out['errors']}"
                else:
                    row["layers"] = keep(out)
        else:
            row = empty_row(res.get("status") or "run_failed")
        arms[arm] = row
        wall = res.get("wall_s")
        seconds[arm] = (wall if wall is not None and wall == wall else 0.0) + score_s
        for d in ("cands", "score"):
            shutil.rmtree(work / d / (name if d == "cands" else f"s{i:02d}"), ignore_errors=True)
    out_cell = {"model": cell["model"], "budget": b, "props": props, "input_metrics": selfrow,
                "input_layers": keep(sig), "arms": arms}
    return out_cell, seconds


def _worker(args: tuple[dict[str, Any], str, str, str, str]) -> tuple[str, float]:
    cell, mesh, fymesher_bin, work_s, ckpt_s = args
    key, work, t0 = f"{cell['model']}@{cell['budget']}", Path(work_s), time.monotonic()
    out_cell, seconds = measure_cell(cell, Path(mesh), route.CliBackend(fymesher_bin, work), work)
    wall = time.monotonic() - t0
    write_json(Path(ckpt_s), {"cell": out_cell, "seconds": seconds, "wall_s": wall})
    return key, wall


def refresh(cells: list[dict[str, Any]], mesh_for: Mapping[str, Path], fymesher_bin: str, work: Path, ckpt: Path, *,
            jobs: int = 2, worker: Any = _worker) -> list[dict[str, Any]]:
    """Checkpoint documents of `cells`, in order; cells with a checkpoint are not measured again."""
    paths = [ckpt / f"{c['model']}@{int(c['budget'])}.json" for c in cells]
    todo = [(c, str(mesh_for[c["model"]]), fymesher_bin, str(work / f"{c['model']}_{c['budget']}"), str(p))
            for c, p in zip(cells, paths) if not p.is_file()]
    print(f"refresh: {len(cells) - len(todo)} cells from checkpoints, {len(todo)} to measure", flush=True)
    failed: list[str] = []
    if todo:
        with ProcessPoolExecutor(max_workers=jobs) as ex:
            futs = {ex.submit(worker, t): f"{t[0]['model']}@{t[0]['budget']}" for t in todo}
            for n, fut in enumerate(as_completed(futs), 1):
                try:
                    key, wall = fut.result()
                    print(f"refresh [{n}/{len(todo)}] {key}: {wall:.0f}s", flush=True)
                except Exception as exc:  # finish the other cells; fail at the end
                    failed.append(f"{futs[fut]}: {exc}")
                    print(f"refresh [{n}/{len(todo)}] FAILED {failed[-1]}", flush=True)
    if failed:
        raise RuntimeError(f"{len(failed)} cells failed: {failed}")
    return [json.loads(p.read_text(encoding="utf-8")) for p in paths]


def new_cells(models_doc: Mapping[str, Any], fymesher_bin: str, work: Path) -> list[dict[str, Any]]:
    """Cells of a held-out model list: the 34 pool arms + 3 Blender arms, at 25 % and 5 % of the input faces."""
    pool = sorted(set(evaluate.pool_arms_from_repo()) | {a for a in fit_tree.POOL_BUILTIN})
    be = route.CliBackend(fymesher_bin, work)
    cells = []
    for m in models_doc["models"]:
        info = be._run_json([fymesher_bin, "info", str(evaluate.CACHE / m["cache_path"])], f"info_{m['id']}")
        tris = int(info["topology"]["faces"])
        for b in evaluate.budgets_for(tris)[:2]:
            cells.append({"model": m["id"], "budget": b, "arms": {a: None for a in (*pool, *BL_NEW)}})
    return cells


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--cells", type=Path)
    src.add_argument("--models", type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--ckpt", required=True, type=Path)
    ap.add_argument("--work", required=True, type=Path)
    ap.add_argument("--fymesher", required=True)
    ap.add_argument("--jobs", type=int, default=2)
    ap.add_argument("--set", dest="set_name", required=True, help="key of the arm seconds, e.g. v1")
    ap.add_argument("--seconds", type=Path, default=None, help="arm seconds file to update")
    ap.add_argument("--overlay-in", type=Path, default=None)
    ap.add_argument("--overlay-out", type=Path, default=None)
    a = ap.parse_args(argv)
    if (a.overlay_in is None) != (a.overlay_out is None):
        ap.error("--overlay-in and --overlay-out go together")
    sha = evaluate._git_short_sha() or "unknown"
    overlay = json.loads(a.overlay_in.read_text(encoding="utf-8")) if a.overlay_in else None
    if a.models:
        models_doc = json.loads(a.models.read_text(encoding="utf-8"))
        cells = new_cells(models_doc, a.fymesher, a.work / "info")
        mesh_for = {m["id"]: evaluate.CACHE / m["cache_path"] for m in models_doc["models"]}
        doc: dict[str, Any] = {"schema": fit_tree.CELLS_SCHEMA}
    else:
        doc = json.loads(a.cells.read_text(encoding="utf-8"))
        cells = evaluate.apply_blender_rows(doc["cells"], overlay) if overlay else doc["cells"]
        mesh_for = {c["model"]: evaluate.CACHE / evaluate.ALL_MODELS[c["model"]] for c in cells}
    done = refresh(cells, mesh_for, a.fymesher, a.work, a.ckpt, jobs=a.jobs)
    out_cells = [d["cell"] for d in done]
    if overlay:
        for c, src_cell in zip(out_cells, doc["cells"]):
            key = f"{c['model']}@{c['budget']}"
            overlay["rows"][key] = {x: c["arms"][x] for x in c["arms"] if x.startswith("bl_")}
            c["arms"] = {x: (src_cell["arms"][x] if x.startswith("bl_") else r) for x, r in c["arms"].items()}
        overlay["provenance"] = (f"FYM-INT301: Blender 5.3.0 candidates regenerated (scripts/bench/baselines) and scored "
                                 f"by `fymesher bench-score` (git {sha}, samples 200000 seed 1); rows that were not `ok` "
                                 "are kept")
        write_json(a.overlay_out, overlay)
    doc["provenance"] = (f"FYM-INT301: every arm re-run and re-scored by the CLI at git {sha} (samples 200000 seed 1, input "
                         "self-score 50000 seed 1), with input properties and the diagnose signals of the live guards; "
                         + ("Blender bl_* rows in this file are history, the current ones are in "
                            "blender_rows_rescored_v1.json; " if overlay else "Blender bl_* rows measured with it; ")
                         + "public models only")
    doc["cells"] = out_cells
    write_json(a.out, doc)
    if a.seconds:
        secs = json.loads(a.seconds.read_text(encoding="utf-8"))
        for d in done:
            c = d["cell"]
            secs["seconds"].setdefault(a.set_name, {}).setdefault(f"{c['model']}@{c['budget']}", {}).update(
                {k: round(v, 3) for k, v in d["seconds"].items()})
        write_json(a.seconds, secs)
    print(f"refresh: {len(out_cells)} cells -> {a.out}; summed cell wall {sum(d['wall_s'] for d in done):.0f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
