"""Pure-Python command lines and result parsing for the FYM-B3 operators (no bpy import).

What lives here: the exact argument lists the add-on passes to `fymesher uv`, `fymesher run` (generated-mesh
consolidation, clean with `fill` / `keep_closed`) and `scripts/structure/run.py` (the function search); the parsing of
the CLI's one stdout JSON object, of its `watertight_check` record (docs/API.md section 2, FYM-WT1) and of exit 3
(output written, watertight rule broken); and the availability check of the function search. The Blender operators in
`cli_ops.py` only add the scene I/O around these, so everything here is tested by the repo-root pytest without Blender.
"""

from __future__ import annotations

import json
import os
import subprocess
import threading
from pathlib import Path
from typing import Any, Sequence

from . import mesh_bridge

WATERTIGHT_EXIT = 3  # the CLI's "output written, but a closed input gave an open output" (docs/API.md section 2)
# FYM-BH1: the CLI's "output written, but more faces than the budget x (1 + tolerance)" (also make_lods.py's code for a
# missed LOD budget). The result is imported; the JSON's `budget_missed` / `budget_check` and stderr say so.
BUDGET_MISSED_EXIT = 4
FILL_MODES = ("minimal", "refine", "fair")  # clean.t210 `fill` (FYM-H1)
UV_SETS = (0, 1)
CONSOLIDATE_RECIPES = {  # variant -> recipes/gallery file (opt-in recipes, not builtins: run from the checkout)
    "SURFACE": "generated_consolidate.json",  # FYM-GM1 / GM1b: zip -> outer skin -> clean keep_closed
    "QUAD": "generated_consolidate_quad.json",  # FYM-GM2: the same, then quads at budget.tris
}
CONSOLIDATE_SAVES = {"SURFACE": "consolidated.glb", "QUAD": "quad/lod0_quads_v01.obj"}
STRUCTURE_RUN = Path("scripts") / "structure" / "run.py"
STRUCTURE_DECLINED_EXIT = 10
ALLOW_OPEN_HINT = "tick 'Allow open' to accept an open result (passes --allow-open)"


class WatertightError(RuntimeError):
    """Exit 3: the CLI wrote its output but a closed input came out open. `watertight` is the parsed record."""

    def __init__(self, message: str, watertight: dict[str, Any] | None, doc: dict[str, Any] | None):
        super().__init__(message)
        self.watertight = watertight
        self.doc = doc


# ---------------------------------------------------------------------------------------------------------------------
# command lines


def uv_args(src: str, dst: str, *, uv_set: int = 0, texture_size: int = 1024, margin_px: int = 4,
            allow_open: bool = False) -> list[str]:
    """`fymesher uv <src> -o <dst> --set S --texture-size N --margin-px M [--allow-open]` (docs/API.md FYM-UV1)."""
    if int(uv_set) not in UV_SETS:
        raise ValueError(f"UV set must be 0 or 1, got {uv_set}")
    if int(uv_set) == 1 and not str(dst).lower().endswith(".glb"):
        raise ValueError("UV set 1 needs a .glb output (TEXCOORD_1)")
    if int(texture_size) < 1 or int(margin_px) < 0:
        raise ValueError("texture size must be >= 1 and margin >= 0")
    args = ["uv", str(src), "-o", str(dst), "--set", str(int(uv_set)), "--texture-size", str(int(texture_size)),
            "--margin-px", str(int(margin_px))]
    return args + (["--allow-open"] if allow_open else [])


def clean_recipe(fill: str = "minimal", keep_closed: bool = False, save: str = "out.glb",
                 extra: dict[str, Any] | None = None) -> dict[str, Any]:
    """A one-step recipe: raw load -> `clean.t210` with `fill` (and `keep_closed` when on) -> save. Run through
    `fymesher run --attributes` so UVs, colours, materials and a skin pass through (docs/API.md FYM-H1, FYM-GM1b)."""
    if fill not in FILL_MODES:
        raise ValueError(f"fill must be one of {', '.join(FILL_MODES)}, got '{fill}'")
    params: dict[str, Any] = {"fill": fill}
    if keep_closed:
        params["keep_closed"] = True
    params.update(extra or {})  # FYM-B5: 'End closed' (close: outer, cut_nonmanifold: false)
    return {"recipe": 1, "id": "blender-addon-clean", "doc": "fymesher_blender: fymesher.clean (FYM-B3)",
            "load": {"weld": {"mode": "raw"}},
            "steps": [{"do": "run", "id": "clean", "module": "clean.t210", "params": params},
                      {"do": "save", "path": save}]}


def run_args(recipe: str, src: str, out_dir: str, *, attributes: bool = True, allow_open: bool = False,
             budget_tris: int | None = None) -> list[str]:
    """`fymesher run <recipe> <src> -o <out_dir> [--set budget.tris=N] [--attributes] [--allow-open]`."""
    args = ["run", str(recipe), str(src), "-o", str(out_dir)]
    if budget_tris is not None:
        if int(budget_tris) < 1:
            raise ValueError(f"budget must be >= 1 triangle, got {budget_tris}")
        args += ["--set", f"budget.tris={int(budget_tris)}"]
    if attributes:
        args.append("--attributes")
    if allow_open:
        args.append("--allow-open")
    return args


def recipes_dir(root: str | Path | None = None) -> Path | None:
    """`<checkout>/recipes/gallery`: $FYMESHER_REPO, else the checkout this add-on runs from, else None."""
    base = Path(root) if root else repo_root()
    if base is None:
        return None
    d = base / "recipes" / "gallery"
    return d if d.is_dir() else None


def consolidate_recipe(variant: str, root: str | Path | None = None) -> tuple[Path | None, str]:
    """(recipe path, '') when the recipe file of `variant` exists, else (None, the reason)."""
    if variant not in CONSOLIDATE_RECIPES:
        return None, f"unknown variant '{variant}'"
    d = recipes_dir(root)
    if d is None:
        return None, "needs a fymesher source checkout (recipes/gallery); set FYMESHER_REPO"
    p = d / CONSOLIDATE_RECIPES[variant]
    if not p.is_file():
        return None, f"recipes/gallery/{CONSOLIDATE_RECIPES[variant]} is not in this checkout"
    return p, ""


def consolidate_args(variant: str, recipe: str, src: str, out_dir: str, *, budget_tris: int = 5000,
                     allow_open: bool = False) -> list[str]:
    """SURFACE: attributes carried (`--attributes`), no budget (the recipe has none). QUAD: `--set budget.tris=N`,
    geometry only (`run --attributes` does not take `quad.route_a` steps)."""
    if variant == "QUAD":
        return run_args(recipe, src, out_dir, attributes=False, allow_open=allow_open, budget_tris=budget_tris)
    return run_args(recipe, src, out_dir, attributes=True, allow_open=allow_open)


def parse_levels(text: str) -> list[str]:
    """'min, 300,3000' -> ['min', '300', '3000']: each entry 'min' or an integer >= 1, no repeats, at least one."""
    out: list[str] = []
    for tok in (text or "").split(","):
        t = tok.strip().lower()
        if not t:
            continue
        if t != "min":
            try:
                n = int(t)
            except ValueError:
                raise ValueError(f"level '{tok.strip()}' is neither 'min' nor a triangle count") from None
            if n < 1:
                raise ValueError(f"level {n} must be >= 1 triangle")
            t = str(n)
        if t in out:
            raise ValueError(f"level '{t}' is given twice")
        out.append(t)
    if not out:
        raise ValueError("give at least one level ('min' or a triangle count)")
    return out


def structure_args(python: str, run_py: str | Path, src: str, out_dir: str, levels: Sequence[str], *,
                   split_parts: bool = False, cli: str | None = None, timeout_s: int = 900) -> list[str]:
    """`<python> scripts/structure/run.py --in SRC --out DIR --levels L [--split parts] --fymesher CLI --timeout T`
    (scripts/structure/README.md; `--levels` selects the terms engine)."""
    args = [str(python), str(run_py), "--in", str(src), "--out", str(out_dir), "--levels", ",".join(levels),
            "--timeout", str(int(timeout_s))]
    if split_parts:
        args += ["--split", "parts"]
    if cli:
        args += ["--fymesher", str(cli)]
    return args


# ---------------------------------------------------------------------------------------------------------------------
# results


def parse_stdout_json(stdout: str) -> dict[str, Any] | None:
    """The CLI's one JSON object on stdout, or None."""
    s = (stdout or "").strip()
    if not s.startswith("{"):
        return None
    try:
        doc = json.loads(s)
    except ValueError:
        return None
    return doc if isinstance(doc, dict) else None


def watertight_of(doc: dict[str, Any] | None) -> dict[str, Any] | None:
    """The `watertight_check` record of a CLI report (top level), or None."""
    if not isinstance(doc, dict):
        return None
    wt = doc.get("watertight_check")
    return wt if isinstance(wt, dict) else None


def watertight_summary(wt: dict[str, Any] | None) -> str:
    """One line for the UI: 'closed in -> closed out', 'open in -> open out (N boundary edges)',
    'closed in -> OPEN out (...)' [+ ', allowed' / ', open by design']."""
    if not wt:
        return "watertight: not checked"
    cin = "closed" if wt.get("input_watertight") else "open"
    if wt.get("watertight"):
        return f"{cin} in -> closed out"
    detail = []
    for key, label in (("boundary_edges", "boundary edges"), ("nonmanifold_edges", "non-manifold edges"),
                       ("inconsistent_edges", "inconsistently wound edges")):
        n = int(wt.get(key) or 0)
        if n:
            detail.append(f"{n} {label}")
    if not detail and wt.get("nonpositive_volume_components"):
        detail.append(f"{int(wt['nonpositive_volume_components'])} non-positive volume components")
    out = "OPEN out" if wt.get("opened") else "open out"
    s = f"{cin} in -> {out}" + (f" ({', '.join(detail)})" if detail else "")
    if wt.get("open_by_design"):
        s += ", open by design"
    elif wt.get("opened") and wt.get("allow_open"):
        s += ", allowed (--allow-open)"
    return s


def watertight_error_message(wt: dict[str, Any] | None, stderr: str = "") -> str:
    """The exit-3 error: what broke, that nothing was imported, and how to accept it."""
    line = next((ln.strip() for ln in (stderr or "").splitlines() if "watertight rule broken" in ln), "")
    why = watertight_summary(wt) if wt else (line or "a closed input gave an open output")
    return f"fymesher: watertight rule broken: {why}; the result was not imported ({ALLOW_OPEN_HINT})"


def budget_missed_message(stderr: str) -> str:
    """The CLI's / make_lods.py's one `budget missed` line (exit 4), else a generic one."""
    for line in reversed((stderr or "").splitlines()):
        if "budget missed" in line:
            return line.strip().removeprefix("fymesher: ").removeprefix("make_lods: ")
    return "budget missed (exit 4): the output has more faces than its budget"


def run_checked(cmd: Sequence[str], *, timeout_s: float = mesh_bridge.DEFAULT_TIMEOUT_S,
                cwd: str | Path | None = None, env: dict[str, str] | None = None
                ) -> tuple[dict[str, Any] | None, subprocess.CompletedProcess]:
    """Run a full command line (exe first) under a timeout. Exit 0 or 4 (written over budget; one `warning` print) ->
    (stdout JSON or None, result); exit 3 -> WatertightError; any other exit, a timeout or a missing program ->
    RuntimeError with the CLI's own message."""
    try:
        res = subprocess.run(list(cmd), capture_output=True, text=True, errors="replace", timeout=float(timeout_s),
                             cwd=str(cwd) if cwd is not None else None, env=env)
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError(f"timed out after {timeout_s:g} s: {' '.join(map(str, cmd[:3]))}") from exc
    except OSError as exc:
        raise RuntimeError(f"cannot start {cmd[0]}: {exc}") from exc
    doc = parse_stdout_json(res.stdout)
    if res.returncode == WATERTIGHT_EXIT and watertight_of(doc) is not None:
        wt = watertight_of(doc)
        raise WatertightError(watertight_error_message(wt, res.stderr), wt, doc)
    if res.returncode == BUDGET_MISSED_EXIT:
        print(f"fymesher: warning: {budget_missed_message(res.stderr)}")
        return doc, res
    if res.returncode != 0:
        msg = mesh_bridge.cli_error_message(res.stdout, res.stderr, res.returncode)
        raise RuntimeError(f"exit {res.returncode}: {msg}")
    return doc, res


def structure_levels(program: dict[str, Any]) -> list[dict[str, Any]]:
    """Per level of `program.json` (schema fymesher.structure_program/2): level, obj file, tris, budget_reached and
    the watertight block as written."""
    out = []
    for lv in program.get("levels") or []:
        comparison = lv.get("comparison")
        note = ""
        if "comparison" in lv:
            if isinstance(comparison, dict) and comparison.get("selected") and comparison.get("why"):
                note = f"; {comparison['selected']}: {comparison['why']}"
            else:
                note = "; not compared"
        if lv.get("cook_failures"):
            note += "; failed cooks: " + ", ".join(lv["cook_failures"])
        out.append({"level": str(lv.get("level")), "obj": lv.get("obj"), "tris": lv.get("tris"),
                    "note": note,
                    "budget_reached": lv.get("budget_reached"), "watertight": lv.get("watertight") or {}})
    return out


def structure_watertight_summary(level_wt: dict[str, Any]) -> str:
    """program.json level `watertight` ({input_closed?, output_boundary_edges}) -> one line."""
    be = level_wt.get("output_boundary_edges")
    cin = level_wt.get("input_closed")
    head = "closed in" if cin else ("open in" if cin is not None else "input not reported")
    if be is None:
        return f"{head} -> output not reported"
    return f"{head} -> closed out" if int(be) == 0 else f"{head} -> open out ({int(be)} boundary edges)"


# ---------------------------------------------------------------------------------------------------------------------
# function search availability


def repo_root() -> Path | None:
    """$FYMESHER_REPO (a checkout with scripts/structure/run.py), else the checkout this add-on runs from."""
    env = os.environ.get("FYMESHER_REPO")
    if env and (Path(env) / STRUCTURE_RUN).is_file():
        return Path(env)
    return mesh_bridge.repo_root()


_FS_CACHE: dict[tuple[str, str], tuple[bool, str]] = {}


def function_search_status(python: str | None = None, root: str | Path | None = None, *,
                           refresh: bool = False, probe: bool = True) -> tuple[bool, str]:
    """(available, reason). Needs a checkout with scripts/structure/run.py and a Python that imports numpy and scipy
    (the terms engine's deps; the input is written as .obj so trimesh is not needed). The Python is $FYMESHER_PYTHON,
    else <checkout>/.venv/bin/python, else python3 (mesh_bridge.find_spike_python). Cached per (python, checkout)."""
    base = Path(root) if root else repo_root()
    if base is None or not (base / STRUCTURE_RUN).is_file():
        return False, "needs a fymesher source checkout with scripts/structure/run.py (set FYMESHER_REPO)"
    py = python or mesh_bridge.find_spike_python()
    if not py:
        return False, "no Python found for scripts/structure (set FYMESHER_PYTHON)"
    key = (str(py), str(base))
    if key in _FS_CACHE and not refresh:
        return _FS_CACHE[key]
    if not probe:
        # UI poll path: never spawn a subprocess; optimistic until a probe (prime_function_search at
        # registration, a panel draw, the execute path) has cached an answer
        return True, ""
    try:
        r = subprocess.run([py, "-c", "import numpy, scipy"], capture_output=True, text=True, errors="replace",
                           timeout=60)
        ok = r.returncode == 0
        reason = "" if ok else ("numpy / scipy not importable by " + py + ": "
                                + ((r.stderr or "").strip().splitlines() or ["?"])[-1])
    except subprocess.TimeoutExpired as exc:
        # transient: not cached, so a later retry (e.g. after installing scipy) probes again
        return False, f"cannot run {py}: {exc}"
    except OSError as exc:
        ok, reason = False, f"cannot run {py}: {exc}"
    _FS_CACHE[key] = (ok, reason)
    return ok, reason


def prime_function_search() -> threading.Thread:
    """Probe once off the UI thread and cache the answer, so the poll path can grey the operator out up front."""
    t = threading.Thread(target=function_search_status, name="fym-fs-probe", daemon=True)
    t.start()
    return t


def clear_function_search_cache() -> None:
    _FS_CACHE.clear()
