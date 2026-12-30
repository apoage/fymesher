"""FYM-Q2: our quad recipes vs what a Blender user gets (QuadriFlow remesh, voxel remesh + quads).

Pure-python core (models, arms, scoring adapters, budget fairness, W/T/L). The scoring is the code behind
docs/QUADS.md: scripts/gallery/quad_metrics.py (crease 35 deg) + `fymesher bench-score <input> <output.obj>
--samples 100000 --seed 1`, applied identically to every arm's polygon OBJ.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "scripts" / "gallery"))
import quad_metrics  # noqa: E402  (the docs/QUADS.md scoring, not forked)

BENCH_ROOT = Path(os.environ.get("FYMESHER_BENCH_DIR", os.path.expanduser("~/.cache/fymesher-bench")))
MEM_LIMIT_BYTES = 12_000_000_000
TIMEOUT_S = 900
SAMPLES = 100_000
CREASE_DEG = 35.0
BUDGET_TOL = 0.05  # faces within 5 % of target, else flagged
SHAPE_BAND = 0.03  # mean_vis within 3 % = tie

# Budgets in quads; ours get budget.tris = 2 x quads (1 quad = 2 tris, as docs/QUADS.md).
BUDGETS_Q = (10000, 2500, 750)

# Class -> our pick among the 4 gallery recipes, fixed from docs/QUADS.md recommendations BEFORE any score:
#   CAD / hard-surface -> quad_hardsurface ("clean CAD" variant)
#   organic scan (closed) -> quad_organic ("clean organic" variant)
#   open shell (open scan) -> quad_scan_open ("open photoscan" variant)
#   multi-part -> quad_default ("recommended general-purpose"; it won flight_helmet 20k/5k and the gear)
CLASS_PICK = {
    "cad": "quad_hardsurface",
    "organic": "quad_organic",
    "open": "quad_scan_open",
    "multipart": "quad_default",
}
CLASS_LABEL = {
    "cad": "CAD / hard-surface",
    "organic": "organic scan",
    "open": "open shell",
    "multipart": "multi-part",
}

# 6 models of docs/QUADS.md + 4 named before measuring (2 organic scans: stanford-bunny (open), gso-squirrel
# (closed); 2 hard-surface: fandisk, quadwild300-hub). All public.
MODELS: dict[str, dict[str, str]] = {
    "gearbox": {"cls": "cad", "rel": "raw/quadwild300-gearbox/gearbox.obj"},
    "flight_helmet": {"cls": "multipart", "rel": "raw/khr-flight-helmet/FlightHelmet.gltf"},
    "armadillo": {"cls": "organic", "rel": "converted/stanford-armadillo.obj"},
    "helen_bust": {"cls": "open", "rel": "raw/si-helen-keller-bust/HK_NPG_75_16-150k-4096.glb"},
    "gopro_clamp": {"cls": "cad", "rel": "converted/t10k-1483721-gopro-longboard-clamp.obj"},
    "double_shell_gear": {"cls": "multipart", "rel": "synthetic/meshes/double_shell_24__gen.glb"},
    "fandisk": {"cls": "cad", "rel": "raw/fandisk/fandisk.obj"},
    "hub": {"cls": "cad", "rel": "raw/quadwild300-hub/Hub.obj"},
    "bunny": {"cls": "open", "rel": "converted/stanford-bunny.obj"},
    "squirrel": {"cls": "organic", "rel": "raw/gso-squirrel/model.obj"},
}
CORE6 = ("gearbox", "flight_helmet", "armadillo", "helen_bust", "gopro_clamp", "double_shell_gear")

OURS_ARMS = ("ours_default", "ours_pick", "ours_flow")
OPT_IN_ARMS = ("ours_quadriflow", "ours_quadriflow_bl")  # not in OURS_ARMS: run with --arms ours_quadriflow
BLENDER_ARMS = ("bl_qf_default", "bl_qf_sharp", "bl_voxel")


def model_path(mid: str) -> Path:
    return BENCH_ROOT / MODELS[mid]["rel"]


def ours_recipe(mid: str, arm: str) -> tuple[str, list[str]]:
    """(recipe path, extra --set list) for one of our arms."""
    pick = CLASS_PICK[MODELS[mid]["cls"]]
    if arm == "ours_default":
        return str(REPO / "recipes" / "gallery" / "quad_default.json"), []
    if arm in ("ours_pick", "ours_matched"):
        return str(REPO / "recipes" / "gallery" / f"{pick}.json"), []
    if arm == "ours_quadriflow":  # FYM-QF2: needs --features quadriflow + FYMESHER_QUADRIFLOW; opt-in arm only
        return str(REPO / "recipes" / "gallery" / "quad_quadriflow.json"), []
    if arm == "ours_quadriflow_bl":  # FYM-QF2: the same module with Blender's bl_qf_default settings, no clean / extras
        return str(REPO / "scripts" / "quadriflow" / "blender_equivalent.json"), []
    if arm == "ours_flow":
        return str(REPO / "recipes" / "gallery" / f"{pick}.json"), ["quad.integer_solver=\"flow\""]
    raise ValueError(arm)


def pick_is_default(mid: str) -> bool:
    return CLASS_PICK[MODELS[mid]["cls"]] == "quad_default"


def voxel_size_for(area: float, target_quads: int) -> float:
    """Initial voxel size: voxel remesh yields about area / s^2 quads."""
    if area <= 0 or target_quads <= 0:
        raise ValueError("area and target must be positive")
    return (area / float(target_quads)) ** 0.5


def budget_flag(tri_equiv: int | None, target_quads: int, tol: float = BUDGET_TOL) -> dict[str, Any]:
    """Budget fairness: tri-equivalents (2 x quads + tris) vs 2 x target quads."""
    if not tri_equiv:
        return {"ratio": None, "flag": True}
    r = tri_equiv / (2.0 * target_quads)
    return {"ratio": r, "flag": abs(r - 1.0) > tol}


def bounded(cmd: list[str], timeout_s: int = TIMEOUT_S, mem: bool = True) -> tuple[int, str, str, float]:
    full = ["timeout", "-s", "KILL", str(timeout_s)]
    if mem:
        full += ["prlimit", f"--as={MEM_LIMIT_BYTES}"]
    t0 = time.monotonic()
    p = subprocess.run(full + cmd, capture_output=True, text=True, stdin=subprocess.DEVNULL)
    return p.returncode, p.stdout, p.stderr, time.monotonic() - t0


def flatten(qm: dict[str, Any], bs: dict[str, Any] | None) -> dict[str, Any]:
    """The compared columns, from quad_metrics output + bench-score JSON."""
    qq = qm.get("quad_quality") or {}
    sg = qm.get("singularities") or {}
    tp = qm.get("topology") or {}
    m = (bs or {}).get("metrics") or {}
    return {
        "faces": qm.get("n_faces"),
        "quads": qm.get("n_quads"),
        "tris": qm.get("n_tris"),
        "ngons": qm.get("n_ngons"),
        "tri_equiv": qm.get("tri_equiv"),
        "quad_share": qm.get("quad_share"),
        "sj_mean": qq.get("scaled_jacobian_mean"),
        "sj_le0": qq.get("scaled_jacobian_lt_0_count"),
        "ang_mean": qq.get("angle_dev_mean_deg"),
        "irr_share": sg.get("irregular_interior_share"),
        "manifold": tp.get("manifold"),
        "watertight": tp.get("watertight"),
        "components": tp.get("components"),
        "boundary_edges": tp.get("boundary_edges"),
        "mean_vis": m.get("mean_vis"),
        "haus_vis": m.get("haus_vis"),
        "iou_min": m.get("sil_iou_min"),
        "hidden_area": m.get("hidden_area_share"),
        "bs_status": (bs or {}).get("status"),
    }


def score_obj(fym_bin: str, ref: Path, obj: Path, target_quads: int, cache_dir: Path) -> dict[str, Any]:
    V, faces = quad_metrics.load_poly_obj(obj)
    qm = quad_metrics.compute_quad_metrics(V, faces, crease_deg=CREASE_DEG, budget_tris=2 * target_quads)
    bs_path = cache_dir / "bench_score.json"
    bs = None
    err = None
    if not bs_path.exists():
        rc, out, se, _ = bounded([fym_bin, "bench-score", str(ref), str(obj), "--samples", str(SAMPLES),
                                  "--seed", "1"], timeout_s=600)
        if rc == 0 and out.strip():
            bs_path.write_text(out, encoding="utf-8")
        else:
            err = f"bench-score rc={rc}: {se.strip()[:200]}"
    if bs_path.exists():
        bs = json.loads(bs_path.read_text(encoding="utf-8"))
    flat = flatten(qm, bs)
    flat.update({"budget_" + k: v for k, v in budget_flag(flat["tri_equiv"], target_quads).items()})
    if err:
        flat["bench_score_error"] = err
    return flat


# ---------------------------------------------------------------- comparison (pure)

def _num(x: Any) -> float | None:
    return float(x) if isinstance(x, (int, float)) and not isinstance(x, bool) else None


def cmp_lower(a: float | None, b: float | None, band: float = 0.0) -> str:
    """W/T/L of a (ours) vs b where lower is better; relative band = tie. Missing side loses."""
    a, b = _num(a), _num(b)
    if a is None and b is None:
        return "T"
    if a is None:
        return "L"
    if b is None:
        return "W"
    if abs(a - b) <= band * max(abs(a), abs(b), 1e-30):
        return "T"
    return "W" if a < b else "L"


def cmp_higher(a: float | None, b: float | None, band: float = 0.0) -> str:
    a2, b2 = _num(a), _num(b)
    return cmp_lower(-a2 if a2 is not None else None, -b2 if b2 is not None else None, band)


def combine(verdicts: list[str]) -> str:
    """A family verdict: W if more W than L, L if more L than W, else T."""
    w, l = verdicts.count("W"), verdicts.count("L")
    return "W" if w > l else ("L" if l > w else "T")


def robust_score(r: dict[str, Any] | None, input_single: bool) -> int:
    """ran + manifold + (single component where the input is): 0..3."""
    if not r or not r.get("ok"):
        return 0
    s = 1
    s += 1 if r.get("manifold") else 0
    if input_single:
        s += 1 if r.get("components") == 1 else 0
    else:
        s += 1
    return s


def families(ours: dict[str, Any] | None, theirs: dict[str, Any] | None, input_single: bool) -> dict[str, str]:
    """W/T/L per metric family, ours vs theirs. A failed run loses every family to a run that finished."""
    o_ok = bool(ours and ours.get("ok"))
    t_ok = bool(theirs and theirs.get("ok"))
    rob = cmp_higher(robust_score(ours, input_single), robust_score(theirs, input_single))
    if not o_ok or not t_ok:
        v = "T" if o_ok == t_ok else ("W" if o_ok else "L")
        return {"SHAPE": v, "QUAD": v, "ROBUST": rob, "TIME": v}
    shape = combine([cmp_lower(ours.get("mean_vis"), theirs.get("mean_vis"), SHAPE_BAND),
                     cmp_higher(ours.get("iou_min"), theirs.get("iou_min"), 0.002)])
    quad = combine([cmp_higher(ours.get("quad_share"), theirs.get("quad_share"), 0.005),
                    cmp_higher(ours.get("sj_mean"), theirs.get("sj_mean"), 0.01),
                    cmp_lower(ours.get("irr_share"), theirs.get("irr_share"), 0.03)])
    tim = cmp_lower(ours.get("seconds"), theirs.get("seconds"), 0.10)
    return {"SHAPE": shape, "QUAD": quad, "ROBUST": rob, "TIME": tim}


def best_ours(rows: list[dict[str, Any]]) -> dict[str, Any] | None:
    """Our best arm in a cell: finished, then budget not flagged, then lowest mean_vis (shape first)."""
    ok = [r for r in rows if r.get("ok") and _num(r.get("mean_vis")) is not None]
    if not ok:
        return rows[0] if rows else None
    ok.sort(key=lambda r: (bool(r.get("budget_flag")), r["mean_vis"]))
    return ok[0]


def tally(verdicts: list[str]) -> str:
    return f"{verdicts.count('W')}/{verdicts.count('T')}/{verdicts.count('L')}"
