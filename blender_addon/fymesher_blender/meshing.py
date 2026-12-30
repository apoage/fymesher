"""Pure-Python command lines, result lines and the capability check of the FYM-B4 'Mesh' panel (no bpy import).

The Blender side (`mesh_panel.py`) only writes the input file, starts the command built here as an asynchronous job
(`live.py`) and imports what it wrote. Every command line, every output path and every result line is built here, so the
repo-root pytest checks them without Blender (blender_addon/tests/test_meshing_b4.py).

Boxes (one per operation; the key is used in property names, object names and the live scheduler):

| key | CLI call |
|---|---|
| lod | `<python> scripts/lod/make_lods.py --in in.glb --out DIR --lods 50,25,10,4 --route auto --fymesher CLI --force` |
| quad | greedy / flow: `fymesher quad in.ply -o DIR --budgets 2F --mode M [--params {"integer_solver":"flow"}] [--guides g]`; quadriflow: `fymesher run recipes/gallery/quad_quadriflow.json in.ply -o DIR --set budget.tris=2F` |
| voxel | `fymesher voxel in.ply -o out.glb --faces N` |
| decimate | keep UVs: `fymesher run decimate.json in.glb -o DIR --attributes` (raw-load recipe, `decimate.qem`); geometry: `fymesher decimate in.ply -o out.glb --target-faces N` (Protect: `in.obj` + `--weights w.json`) |
| clean / uv / consolidate / fsearch | the FYM-B3 command lines (`commands.py`) |
| router | `<python> scripts/router/route.py --in in.ply --budget N --out DIR --purpose P [--want quads] --fymesher CLI` |
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any, Sequence

from . import commands, mesh_bridge

BOXES = ("lod", "quad", "voxel", "decimate", "clean", "uv", "consolidate", "fsearch", "router")
BOX_LABELS = {"lod": "LOD chain", "quad": "Quad remesh", "voxel": "Voxel remesh", "decimate": "Decimate",
              "clean": "Clean / fill", "uv": "UV unwrap", "consolidate": "Consolidate generated mesh",
              "fsearch": "Function search levels", "router": "Auto (router)"}
# the name part of a result object: <source>_<TAG>_<faces>f (LODs: <source>_LOD<n>)
BOX_TAGS = {"quad": "quad", "voxel": "voxel", "decimate": "dec", "clean": "clean", "uv": "uv",
            "consolidate": "consolidated", "fsearch": "fs", "router": "auto"}
QUAD_SOLVERS = ("greedy", "flow", "quadriflow")
QUAD_MODES = ("quad-dominant", "quad")
LOD_ROUTES = ("auto", "keep-uv", "bake", "best")
ROUTER_PURPOSES = ("static_prop", "low_poly")
MAKE_LODS = Path("scripts") / "lod" / "make_lods.py"
ROUTE_PY = Path("scripts") / "router" / "route.py"
QUADRIFLOW_RECIPE = Path("recipes") / "gallery" / "quad_quadriflow.json"
QUADRIFLOW_ENV = "FYMESHER_QUADRIFLOW"  # the upstream executable (crates/fymesher-quadriflow)
QUAD_RESULT = "lod0_quads_v01.obj"
DEFAULT_LIVE_MAX_FACES = 200_000


# ---------------------------------------------------------------------------------------------------------------------
# value parsing


def parse_lod_levels(text: str) -> list[int]:
    """'50, 25,10,4' -> [50, 25, 10, 4]: percentages of the input faces, each 1..99, strictly decreasing."""
    out: list[int] = []
    for tok in (text or "").split(","):
        t = tok.strip().rstrip("%").strip()
        if not t:
            continue
        try:
            n = int(t)
        except ValueError:
            raise ValueError(f"LOD level '{tok.strip()}' is not a whole percentage") from None
        if not 1 <= n <= 99:
            raise ValueError(f"LOD level {n} must be 1..99 (% of the input faces)")
        if out and n >= out[-1]:
            raise ValueError("LOD levels must decrease (e.g. 50,25,10,4)")
        out.append(n)
    if not out:
        raise ValueError("give at least one LOD level, e.g. 50,25,10,4")
    return out


def decimate_target(faces_in: int, *, use_ratio: bool, ratio: float, target: int) -> int:
    """The decimate face target: round(ratio * input faces) (at least 4) or the absolute target."""
    if use_ratio:
        if not 0.0 < float(ratio) <= 1.0:
            raise ValueError(f"ratio must be in (0, 1], got {ratio}")
        return max(4, int(round(float(ratio) * int(faces_in))))
    if int(target) < 4:
        raise ValueError(f"target faces must be >= 4, got {target}")
    return int(target)


# ---------------------------------------------------------------------------------------------------------------------
# command lines: each returns (argv, cwd or None, result path(s))


def _allow(args: list[str], allow_open: bool) -> list[str]:
    return args + (["--allow-open"] if allow_open else [])


def quad_cmd(cli: str, src: str, out_dir: str, *, faces: int, solver: str = "greedy", mode: str = "quad-dominant",
             guides: str | None = None, root: str | Path | None = None, allow_open: bool = False
             ) -> tuple[list[str], str]:
    """Quad remesh to `faces` quads (the CLI counts triangles: budget = 2 x faces). Returns (argv, the quad OBJ)."""
    if solver not in QUAD_SOLVERS:
        raise ValueError(f"solver must be one of {', '.join(QUAD_SOLVERS)}, got '{solver}'")
    if mode not in QUAD_MODES:
        raise ValueError(f"mode must be one of {', '.join(QUAD_MODES)}, got '{mode}'")
    if int(faces) < 8:
        raise ValueError(f"target faces must be >= 8, got {faces}")
    budget = 2 * int(faces)
    if solver == "quadriflow":
        base = Path(root) if root else commands.repo_root()
        recipe = (base / QUADRIFLOW_RECIPE) if base else None
        if recipe is None or not recipe.is_file():
            raise ValueError("QuadriFlow needs the checkout's recipes/gallery/quad_quadriflow.json (set the checkout)")
        args = [cli, "run", str(recipe), str(src), "-o", str(out_dir), "--set", f"budget.tris={budget}"]
        return _allow(args, allow_open), str(Path(out_dir) / "quad" / QUAD_RESULT)
    args = [cli, "quad", str(src), "-o", str(out_dir), "--budgets", str(budget), "--mode", mode]
    if solver == "flow":
        args += ["--params", json.dumps({"integer_solver": "flow"}, separators=(",", ":"))]
    if guides:
        args += ["--guides", str(guides)]
    return _allow(args, allow_open), str(Path(out_dir) / QUAD_RESULT)


def voxel_cmd(cli: str, src: str, dst: str, *, faces: int, allow_open: bool = False) -> list[str]:
    """`fymesher voxel SRC -o DST --faces N` (voxel at 8 x N, QEM to N; closed manifold outer shell)."""
    if int(faces) < 4:
        raise ValueError(f"target faces must be >= 4, got {faces}")
    return _allow([cli, "voxel", str(src), "-o", str(dst), "--faces", str(int(faces))], allow_open)


# the keep-UV candidate of scripts/lod/make_lods.py (FYM-LOD1, `keep_uv_recipe` + `CLEAN_PARAMS`): weld 1e-7 with no
# repairs, then decimate.qem with `attributes.seam_mode: slide` (UV seams slide instead of locking the collapse)
KEEP_UV_CLEAN = {"weld": 1e-7, "min_escapes": 0, "strip": False, "strip_after_seal": False, "repair_k3": False,
                 "repair_partner": False, "repair_patches": False, "fix_nonmanifold": False, "fix_orientation": False,
                 "seal": False, "passes": 1}


def decimate_recipe(target_faces: int, save: str = "out.glb") -> dict[str, Any]:
    """Keep-UV decimation for `run --attributes` (UVs / materials / colours / the skin carried): the LOD chain's keep-UV
    recipe at one target. Raw load (builtin:decimate welds first, which `--attributes` refuses)."""
    return {"recipe": 1, "id": "blender-addon-decimate", "doc": "fymesher_blender: Mesh panel decimate, keep UVs "
            "(FYM-B4; the keep-UV recipe of scripts/lod/make_lods.py)",
            "load": {"weld": {"mode": "raw"}},
            "steps": [{"do": "run", "id": "clean", "module": "clean.t210", "params": dict(KEEP_UV_CLEAN)},
                      {"do": "run", "id": "dec", "module": "decimate.qem",
                       "params": {"target_faces": int(target_faces), "attributes": {"seam_mode": "slide"}}},
                      {"do": "save", "id": "out", "path": save}]}


def decimate_cmd(cli: str, src: str, out: str, *, target_faces: int, keep_uvs: bool, recipe_path: str | None = None,
                 weights: str | None = None, allow_open: bool = False,
                 allow_volume_loss: bool = False) -> tuple[list[str], str]:
    """Keep UVs: `run RECIPE SRC(.glb) -o OUT_DIR --attributes` -> OUT_DIR/out.glb. Else plain `decimate` (with the
    `fym_protect` weights when given) -> OUT (.obj). Weights are geometry only: not with keep UVs.
    `allow_volume_loss` (plain `decimate` only: `run --attributes` has no volume stop) continues past it."""
    if int(target_faces) < 4:
        raise ValueError(f"target faces must be >= 4, got {target_faces}")
    if keep_uvs:
        if weights:
            raise ValueError("protect weights (fym_protect) work on the geometry-only path: untick 'Keep UVs'")
        if not recipe_path:
            raise ValueError("keep UVs needs the decimate recipe file")
        return ([cli, *commands.run_args(recipe_path, src, out, attributes=True, allow_open=allow_open)],
                str(Path(out) / "out.glb"))
    args = [cli, "decimate", str(src), "-o", str(out), "--target-faces", str(int(target_faces))]
    if weights:
        args += ["--weights", str(weights)]
    if allow_volume_loss:
        args.append("--allow-volume-loss")
    return _allow(args, allow_open), str(out)


def source_flag(value: str | None) -> str | None:
    """FYM-KL2: the panel's 'Source' value -> `--source` value (None = AUTO = no flag: the command before KL2)."""
    if value is None:
        return None
    v = str(value).upper()
    if v not in SOURCE_VALUES:
        raise ValueError(f"source must be one of {', '.join(SOURCE_VALUES)}, got '{value}'")
    return {"AUTO": None, "GENERATED": "generated", "AUTHORED": "authored"}[v]


def script_supports_source(root: str | Path | None, rel: Path) -> bool:
    """the checkout's make_lods.py / route.py takes `--source` (FYM-KL2)?"""
    if not root:
        return False
    try:
        return '"--source"' in (Path(root) / rel).read_text(encoding="utf-8")
    except OSError:
        return False


def lod_cmd(python: str, root: str | Path, cli: str, src_glb: str, out_dir: str, levels: Sequence[int], *,
            route: str = "auto", source: str | None = None) -> list[str]:
    """`<python> scripts/lod/make_lods.py --in SRC --out DIR --lods L --route R [--source S] --fymesher CLI --force`.
    FYM-KL2 `source` (panel 'Source': AUTO / GENERATED / AUTHORED): GENERATED with route auto = `--source generated`
    and NO --route (the hint picks the aggressive route); an explicit route other than auto is passed and wins."""
    if route not in LOD_ROUTES:
        raise ValueError(f"route must be one of {', '.join(LOD_ROUTES)}, got '{route}'")
    if not levels:
        raise ValueError("give at least one LOD level")
    sf = source_flag(source)
    if sf is not None and not script_supports_source(root, MAKE_LODS):
        raise ValueError("'Source' needs a scripts/lod/make_lods.py with --source (FYM-KL2); this checkout has none")
    rt = [] if (sf == "generated" and route == "auto") else ["--route", route]
    return [str(python), str(Path(root) / MAKE_LODS), "--in", str(src_glb), "--out", str(out_dir),
            "--lods", ",".join(str(int(x)) for x in levels), *rt, *(["--source", sf] if sf else []),
            "--fymesher", str(cli), "--force"]


def lod_results(out_dir: str | Path) -> list[dict[str, Any]]:
    """[{n, file, faces, route, target}] of the LODs with a file, from DIR/lods.json (schema fymesher.lods/1; rows
    `{"name": "LOD<n>", "file": "LOD<n>.glb" | null, "route", "faces", "target"}`), LOD0 (the input copy) first."""
    doc = json.loads((Path(out_dir) / "lods.json").read_text(encoding="utf-8"))
    out = []
    for r in doc.get("lods") or []:
        m = re.fullmatch(r"LOD(\d+)", str(r.get("name") or ""))
        if m is None or not r.get("file"):
            continue
        out.append({"n": int(m.group(1)), "file": str(Path(out_dir) / Path(str(r["file"])).name),
                    "faces": r.get("faces"), "route": r.get("route"), "target": r.get("target"),
                    "reached": r.get("reached")})
    return sorted(out, key=lambda r: r["n"])


GENERATED_MODES = ("OFF", "AUTO", "ON")  # FYM-R6: the panel's 'Generated mesh' choice; default OFF (as before)


def generated_mode(generated: bool | str) -> str:
    """'off' | 'auto' | 'on' from the panel value (OFF / AUTO / ON) or the FYM-B5 bool (True = the old checkbox =
    `--consolidate auto`)."""
    if generated is True:
        return "auto"
    if generated is False or generated is None:
        return "off"
    m = str(generated).lower()
    if m not in ("off", "auto", "on"):
        raise ValueError(f"generated must be one of {', '.join(GENERATED_MODES)}, got '{generated}'")
    return m


def router_cmd(python: str, root: str | Path, cli: str, src: str, out_dir: str, *, budget: int,
               purpose: str = "static_prop", want_quads: bool = False, generated: bool | str = False,
               inner_parts: str | None = None, source: str | None = None) -> list[str]:
    """`<python> scripts/router/route.py --in SRC --budget N --out DIR --purpose P [--want quads]
    [--consolidate auto|on] --fymesher CLI` (`generated`: the 'Generated mesh' choice, FYM-B5 / FYM-R6: OFF = no flag,
    AUTO = `--consolidate auto` (the router decides from `fymesher diagnose`, FYM-R6), ON = `--consolidate on` (the
    consolidation arm always runs; the inner-parts safety net still applies); True = AUTO (the FYM-B5 checkbox).
    AUTO needs a route.py with --consolidate (FYM-R5), ON one with --consolidate-rule (FYM-R6)).
    FYM-K1 `inner_parts`: the panel's 'Inner parts' value (TARGET / KEEP / DROP, see INNER_PARTS_ITEMS): TARGET = no
    flag (the purpose's rule file decides: static_prop keeps, low_poly drops), KEEP / DROP = `--inner-parts keep|drop`
    (needs a route.py with --inner-parts)."""
    if purpose not in ROUTER_PURPOSES:
        raise ValueError(f"purpose must be one of {', '.join(ROUTER_PURPOSES)}, got '{purpose}'")
    if int(budget) < 4:
        raise ValueError(f"budget must be >= 4 triangles, got {budget}")
    args = [str(python), str(Path(root) / ROUTE_PY), "--in", str(src), "--budget", str(int(budget)),
            "--out", str(out_dir), "--purpose", purpose]
    if want_quads:
        args += ["--want", "quads"]
    ip = inner_parts_flag(inner_parts)
    if ip is not None:
        if not route_supports_inner_parts(root):
            raise ValueError("'Inner parts' needs a scripts/router/route.py with --inner-parts (FYM-K1); this "
                             "checkout's router has none")
        args += ["--inner-parts", ip]
    mode = generated_mode(generated)
    if mode != "off":
        if not route_supports_consolidate(root):
            raise ValueError("'Generated mesh' needs a scripts/router/route.py with --consolidate (FYM-R5); this "
                             "checkout's router has none")
        if mode == "on" and not route_supports_consolidate_on(root):
            raise ValueError("'Generated mesh: On' needs a scripts/router/route.py with --consolidate on (FYM-R6); "
                             "this checkout's router has none")
        args += ["--consolidate", mode]
    sf = source_flag(source)  # FYM-KL2: the hint; the explicit 'Generated mesh' / 'Inner parts' flags above win
    if sf is not None:
        if not script_supports_source(root, ROUTE_PY):
            raise ValueError("'Source' needs a scripts/router/route.py with --source (FYM-KL2); this checkout has none")
        args += ["--source", sf]
    return args + ["--fymesher", str(cli)]


ROUTER_CLI_AS_BYTES = 12_000_000_000  # scripts/router/route.py: `prlimit --as` on every CLI call it makes (self.mem)


def router_limit_problem(hard_as: int | None = None) -> str:
    """'' or why the router cannot run here: it puts `prlimit --as=12 GB` on its CLI calls, which fails (EPERM) when
    this process already runs under a lower hard address-space limit (e.g. Blender started under `prlimit`)."""
    if hard_as is None:
        import resource

        hard_as = resource.getrlimit(resource.RLIMIT_AS)[1]
        if hard_as == resource.RLIM_INFINITY:
            return ""
    if hard_as < 0 or hard_as >= ROUTER_CLI_AS_BYTES:
        return ""
    return (f"the router sets a {ROUTER_CLI_AS_BYTES / 1e9:g} GB address-space limit on its CLI calls, but this "
            f"Blender runs under a lower hard limit ({hard_as / 1e9:.1f} GB): start Blender without it")


def router_result(out_dir: str | Path) -> dict[str, Any]:
    """{status, arm, mesh, quad_mesh, why} from DIR/route.json (schema fymesher.route/1)."""
    p = Path(out_dir) / "route.json"
    if not p.is_file():
        return {"status": "missing", "arm": None, "mesh": None, "quad_mesh": None, "why": "route.json not written"}
    doc = json.loads(p.read_text(encoding="utf-8"))
    w = doc.get("winner") or {}
    why = ""
    if doc.get("status") != "ok":
        bf = doc.get("best_failing") or {}
        why = f"no candidate passed the guards (best failing: {bf.get('arm', '?')}: " \
              f"{'; '.join(map(str, bf.get('guard_reasons') or bf.get('reasons') or []))[:160]})"
    return {"status": doc.get("status"), "arm": w.get("arm"), "mesh": w.get("mesh"), "quad_mesh": w.get("quad_mesh"),
            "why": why}


# ---------------------------------------------------------------------------------------------------------------------
# result lines


def edge_stats(faces: Sequence[Sequence[int]], verts: Sequence[Sequence[float]] | None = None) -> tuple[int, int]:
    """(boundary edges, non-manifold edges) of a polygon list (an edge used once / more than twice). With `verts`,
    vertices at exactly the same position count as one (a glTF import splits them at UV seams and hard normals)."""
    canon: list[int] | None = None
    if verts is not None:
        first: dict[tuple[float, float, float], int] = {}
        canon = [first.setdefault((float(x), float(y), float(z)), i) for i, (x, y, z) in enumerate(verts)]
    use: dict[tuple[int, int], int] = {}
    for f in faces:
        n = len(f)
        for i in range(n):
            a, b = int(f[i]), int(f[(i + 1) % n])
            if canon is not None:
                a, b = canon[a], canon[b]
            if a == b:
                continue
            k = (a, b) if a < b else (b, a)
            use[k] = use.get(k, 0) + 1
    return sum(1 for c in use.values() if c == 1), sum(1 for c in use.values() if c > 2)


def result_line(faces: int, quads: int, boundary: int, nonmanifold: int, seconds: float | None,
                show_quads: bool = False) -> str:
    """'1,234 faces, 96 % quads, WATERTIGHT, 3.1 s' / '..., OPEN 12' (boundary + non-manifold edges)."""
    parts = [f"{int(faces):,} faces"]
    if show_quads and faces:
        parts.append(f"{100.0 * quads / faces:.0f} % quads")
    n_open = int(boundary) + int(nonmanifold)
    parts.append("WATERTIGHT" if n_open == 0 else f"OPEN {n_open}")
    if seconds is not None:
        parts.append(f"{float(seconds):.1f} s")
    return ", ".join(parts)


def budget_note(doc: dict[str, Any] | None) -> str:
    """'budget 484 not reached' when a step of the CLI report says so (decimate.qem keep-UV stalls on UV seams and
    locked edges: the report's `budget_reached` / `target_faces`), else ''."""
    def walk(o):
        if isinstance(o, dict):
            if o.get("budget_reached") is False and o.get("target_faces") is not None:
                return f"budget {int(o['target_faces']):,} not reached"
            for v in o.values():
                r = walk(v)
                if r:
                    return r
        elif isinstance(o, list):
            for v in o:
                r = walk(v)
                if r:
                    return r
        return ""
    return walk(doc) if doc else ""


def result_name(source: str, box: str, faces: int) -> str:
    """'<source>_<tag>_<faces>f', e.g. 'Suzanne_quad_480f' (what made it + its face count)."""
    return f"{source}_{BOX_TAGS[box]}_{int(faces)}f"


def lod_name(source: str, n: int) -> str:
    return f"{source}_LOD{int(n)}"


# ---------------------------------------------------------------------------------------------------------------------
# capability check ('Check' button) and availability


def find_quadriflow() -> str | None:
    """The upstream QuadriFlow executable the CLI will run: $FYMESHER_QUADRIFLOW, else `quadriflow` on PATH."""
    env = os.environ.get(QUADRIFLOW_ENV)
    if env and os.path.isfile(env):
        return env
    return shutil.which("quadriflow")


def parse_capabilities(version_stdout: str, modules_doc: dict[str, Any] | None) -> dict[str, Any]:
    """{version, modules: [ids], quadriflow_module: bool} from `fymesher --version` and `fymesher modules --json`."""
    mods = []
    for m in (modules_doc or {}).get("modules") or []:
        mid = m.get("id") or m.get("name")
        if mid:
            mods.append(str(mid))
    return {"version": (version_stdout or "").strip() or "?", "modules": mods,
            "quadriflow_module": "quad.quadriflow" in mods}


_CAPS: dict[tuple[str, float], dict[str, Any]] = {}


def cli_capabilities(cli: str | None, *, refresh: bool = False, timeout_s: float = 30.0) -> dict[str, Any]:
    """Run `fymesher --version` + `modules --json` (cached per path + mtime). {ok, error, version, modules, ...}."""
    if not cli:
        return {"ok": False, "error": "the fymesher CLI was not found (set the path in the add-on preferences, "
                                      "FYMESHER_BIN, or put fymesher on PATH)", "version": None, "modules": [],
                "quadriflow_module": False}
    try:
        key = (str(cli), os.path.getmtime(cli))
    except OSError as exc:
        return {"ok": False, "error": f"cannot read {cli}: {exc}", "version": None, "modules": [],
                "quadriflow_module": False}
    if key in _CAPS and not refresh:
        return _CAPS[key]
    try:
        v = subprocess.run([cli, "--version"], capture_output=True, text=True, timeout=timeout_s)
        m = subprocess.run([cli, "modules", "--json"], capture_output=True, text=True, timeout=timeout_s)
    except (OSError, subprocess.TimeoutExpired) as exc:
        caps = {"ok": False, "error": f"cannot run {cli}: {exc}", "version": None, "modules": [],
                "quadriflow_module": False}
    else:
        if v.returncode != 0 or m.returncode != 0:
            caps = {"ok": False, "error": mesh_bridge.cli_error_message(m.stdout or v.stdout, m.stderr or v.stderr,
                                                                        m.returncode or v.returncode),
                    "version": (v.stdout or "").strip() or None, "modules": [], "quadriflow_module": False}
        else:
            caps = {"ok": True, "error": "", **parse_capabilities(v.stdout, commands.parse_stdout_json(m.stdout))}
    _CAPS[key] = caps
    return caps


def quadriflow_status(caps: dict[str, Any]) -> tuple[bool, str]:
    """(available, reason): the CLI lists quad.quadriflow (built --features quadriflow) AND the upstream executable is
    found AND the checkout has the recipe."""
    if not caps.get("ok"):
        return False, caps.get("error") or "CLI not checked"
    if not caps.get("quadriflow_module"):
        return False, "this CLI was built without --features quadriflow (no quad.quadriflow module)"
    if not find_quadriflow():
        return False, "upstream QuadriFlow executable not found (set it in the preferences or FYMESHER_QUADRIFLOW)"
    root = commands.repo_root()
    if root is None or not (root / QUADRIFLOW_RECIPE).is_file():
        return False, "needs the checkout's recipes/gallery/quad_quadriflow.json (set the checkout path)"
    return True, ""


def script_status(rel: Path) -> tuple[bool, str]:
    """(available, reason) of a checkout script (scripts/lod/make_lods.py, scripts/router/route.py)."""
    root = commands.repo_root()
    if root is None or not (root / rel).is_file():
        return False, f"needs a fymesher checkout with {rel.as_posix()} (set the checkout path)"
    return True, ""


def clear_caches() -> None:
    _CAPS.clear()
    commands.clear_function_search_cache()


# ---------------------------------------------------------------------------------------------------------------------
# FYM-B5: big meshes (diagnose, close, pre-pass, generated, keep-UV floor, mesh from FILE, reduced import)

DIAGNOSE_JSON = "diagnose.json"
DIAGNOSE_MARK = "defects.glb"
MARK_RING = "context_ring"  # the grey 2-ring material of the mark GLB (crates/fymesher-core/src/diagnose/mark.rs)
MESH_FILE_EXTS = (".glb", ".gltf", ".obj", ".ply")
DEFAULT_PREVIEW_FACES = 200_000
PREPASS_MODES = ("off", "on", "auto")
PREPASS_BOXES = ("decimate", "quad", "voxel")  # panel boxes whose CLI command may take --prepass (FYM-P3 / P5); the
# clean box runs `run --attributes`, which refuses a pre-pass
# measured texts (FYM-P5 hand-back, held-out 8 M rows; 'error' = mean / Hausdorff distance ratio pre-pass / direct)
PREPASS_WARN = {
    "decimate": "pre-pass: 0.14-0.25x the time at 8 M faces, but more error: organic mean x1.13, hard-surface "
                "Hausdorff x1.27 (FYM-P5; outside the 1 dB band, so off by default)",
    "quad": "pre-pass: organic Hausdorff x3.48 at 8 M faces (quads lose detail), hard-surface x0.83; generated 1.18x "
            "slower (FYM-P5; off by default)",
    "voxel": "pre-pass: 0.43-0.62x the time at 8 M faces, error within 1 dB on 3/3 held-out models (FYM-P5)",
    "clean": "pre-pass: the clean result is of the pre-pass surface, not of the input; a closed hard-surface input "
             "came out open (FYM-P5)",
}
PREPASS_AUTO_NOTE = "auto runs the pre-pass only above 4,000,000 input faces (--prepass-threshold)"
PREPASS_KEEP_UV_REFUSAL = ("the pre-pass carries positions only (FYM-P5: `run --attributes --prepass` is refused): "
                           "untick 'Keep UVs' or set Pre-pass off")
FILL_TIPS = {  # one line each, from measured facts (FYM-H1 / FYM-C1 hand-backs)
    "minimal": "Liepa 2003 min-weight fill: fewest new faces; on a hi-res scan 11,384 of 29,721 fill faces got "
               "zero-area UVs (FYM-C1)",
    "refine": "+ Liepa refinement: fill triangles at the loop's edge density",
    "fair": "+ Liepa fairing: smooth fill patches, best on scans (C1: 3 of 227,485 zero-area UVs); rounds "
            "90-degree creases of hard-surface holes",
}
CLOSE_TIP = ("End closed (clean close: outer, FYM-C1): closing rounds (MeshFix-style erosion + re-fill), a forced last "
             "fill, then the outer skin. Measured: a 17.4 M-face scan ended watertight at 4.9 M faces in 33 min "
             "(plain clean: 21 min, 12,336 open edges); 18 public models: watertight 14 -> 17. Under 'Keep UVs' the "
             "non-manifold cut is turned off (with it 1,015 non-manifold edges stayed)")
GENERATED_TIP = ("Generated mesh (AI / photogrammetry output): lets the router try consolidation (outer skin, "
                 "buried parts dropped). Off (default): never. Auto: route.py --consolidate auto, the router decides "
                 "from `fymesher diagnose` (double shells / buried cavities, never when a deliberate inner part is "
                 "found; FYM-R6). On: route.py --consolidate on, the arm always runs; a candidate that drops closed "
                 "inner parts cannot win (FYM-R6 safety net). Why not always: on assets with deliberate inner parts "
                 "consolidation destroys them (FYM-R5v: eyeballs, an enclosed crate, liquid in a bottle, a bulb)")
GENERATED_ITEMS = [("OFF", "Off", "no consolidation arm (the router before FYM-R5)"),
                   ("AUTO", "Auto", "route.py --consolidate auto: the arm runs when `fymesher diagnose` finds a "
                                    "generated double shell or buried cavities and no deliberate inner part (FYM-R6)"),
                   ("ON", "On", "route.py --consolidate on: the arm always runs (the inner-parts safety net still "
                                "applies)")]
# FYM-K1: ONE control for the clean and router boxes. TARGET (default) = what the target asks for (router: the purpose's
# rule file, static_prop keeps / low_poly drops; clean: keep); KEEP = always keep; DROP = remove (aggressive).
INNER_PARTS_ITEMS = [("TARGET", "By target", "keep or drop as the router's purpose says (static_prop keeps, low_poly "
                                             "drops hidden interiors by design); Clean keeps"),
                     ("KEEP", "Keep", "keep deliberate inner parts (a bulb, a bottle's liquid, screws): closed parts "
                                      "nested inside another part are put back unchanged"),
                     ("DROP", "Remove (aggressive)", "drop hidden inner parts with the hidden faces (the result "
                                                     "before FYM-K1): fewer faces, outer shell only")]
INNER_PARTS_VALUES = tuple(k for k, _, _ in INNER_PARTS_ITEMS)
# FYM-KL2: ONE drop-down for the LOD and router boxes: where the mesh came from (make_lods.py / route.py --source).
SOURCE_ITEMS = [("AUTO", "Auto", "unchanged: the conservative line; the tools print advice when the mesh looks "
                                 "generated"),
                ("GENERATED", "Generated (aggressive)", "AI-generated / scanned: inner parts dropped, consolidated, "
                                                        "outer skin closed; LODs take the aggressive route (new UVs + "
                                                        "bake)"),
                ("AUTHORED", "Authored (conservative)", "hand-made asset: inner parts kept, no consolidation, even "
                                                        "when the mesh looks generated")]
SOURCE_VALUES = tuple(k for k, _, _ in SOURCE_ITEMS)
SOURCE_TIP = "where the mesh came from: generated meshes are handled aggressively (--source)"
INNER_PARTS_TIP = "what happens to deliberate inner parts (closed parts nested inside another part)"
EXPORT_RATE_NOTE = "export formula: see docs/blender/N_PANEL_v05.md (measured at 0.1 / 0.4 M faces)"


def diagnose_cmd(cli: str, src: str, json_out: str, mark_out: str | None = None, *, self_intersections: bool = False,
                 visibility: bool = False) -> list[str]:
    """`fymesher diagnose SRC --json J [--mark M] [--self-intersections] [--visibility]` (read-only, exit 0 with
    findings, 2 = unreadable; FYM-DG1)."""
    args = [cli, "diagnose", str(src), "--json", str(json_out)]
    if mark_out:
        args += ["--mark", str(mark_out)]
    if self_intersections:
        args.append("--self-intersections")
    if visibility:
        args.append("--visibility")
    return args


def diagnose_summary(doc: dict[str, Any]) -> dict[str, Any]:
    """{watertight, lines, findings: [{finding, count, command, does}], by_class, mark: {written, path, faces,
    faces_per_class}} of a diagnose report (docs/schemas/diagnose.schema.json)."""
    v = doc.get("verdict") or {}
    wt = bool(v.get("watertight"))
    ws = v.get("watertight_summary") or {}
    findings = []
    for f in v.get("findings") or []:
        cmds = f.get("commands") or []
        findings.append({"finding": str(f.get("finding")), "count": int(f.get("count") or 0),
                         "command": str(cmds[0].get("command")) if cmds else "",
                         "does": str(cmds[0].get("does")) if cmds else ""})
    head = "WATERTIGHT: yes" if wt else "WATERTIGHT: no"
    if ws:
        head += (f" ({int(ws.get('faces') or 0):,} faces, {int(ws.get('components') or 0)} parts, "
                 f"{int(ws.get('boundary_edges') or 0):,} boundary + {int(ws.get('nonmanifold_edges') or 0):,} "
                 "non-manifold edges)")
    lines = [head]
    if not findings:
        lines.append("no findings" + (" (clean)" if v.get("clean") else ""))
    for f in findings:
        lines.append(f"{f['finding'].replace('_', ' ')}: {f['count']:,}" + (f" -> {f['command']}" if f["command"]
                                                                            else ""))
    m = doc.get("mark") or {}
    return {"watertight": wt, "clean": bool(v.get("clean")), "lines": lines, "findings": findings,
            "by_class": dict((doc.get("components") or {}).get("by_class") or {}),
            "mark": {"written": bool(m.get("written")), "path": m.get("path"), "faces": m.get("faces"),
                     "faces_per_class": dict(m.get("faces_per_class") or {}),
                     "truncated": list(m.get("truncated_classes") or [])}}


def defect_class_of(material_name: str) -> str | None:
    """'defect_boundary' -> 'boundary'; the grey ring -> 'ring'; anything else None."""
    n = str(material_name or "").split(".")[0]
    if n == MARK_RING:
        return "ring"
    return n[len("defect_"):] if n.startswith("defect_") else None


def clean_close_params(close: bool, keep_uvs: bool) -> dict[str, Any]:
    """The clean.t210 params 'End closed' adds: {"close": "outer"} (+ "cut_nonmanifold": false under --attributes:
    FYM-C1 measured 1,015 non-manifold edges left with the A11 cut on, 0 with it off)."""
    if not close:
        return {}
    out: dict[str, Any] = {"close": "outer"}
    if keep_uvs:
        out["cut_nonmanifold"] = False
    return out


def prepass_args(mode: str) -> list[str]:
    if mode not in PREPASS_MODES:
        raise ValueError(f"pre-pass must be one of {', '.join(PREPASS_MODES)}, got '{mode}'")
    return [] if mode == "off" else ["--prepass", mode]


_HELP: dict[tuple[str, float, str], str] = {}


def cli_help(cli: str | None, sub: str, timeout_s: float = 20.0) -> str:
    """`<cli> <sub> --help` (cached per path + mtime); '' when it cannot run."""
    if not cli:
        return ""
    try:
        key = (str(cli), os.path.getmtime(cli), sub)
    except OSError:
        return ""
    if key not in _HELP:
        try:
            r = subprocess.run([cli, sub, "--help"], capture_output=True, text=True, timeout=timeout_s)
            _HELP[key] = r.stdout if r.returncode == 0 else ""
        except (OSError, subprocess.TimeoutExpired):
            _HELP[key] = ""
    return _HELP[key]


def cli_has_flag(cli: str | None, sub: str, flag: str) -> bool:
    return re.search(rf"(^|\s){re.escape(flag)}[\s,<=]", cli_help(cli, sub), re.M) is not None


def prepass_problem(box: str, mode: str, *, keep_uvs: bool = False, cli_supports: bool = True) -> str:
    """'' or why this pre-pass setting cannot run (keep-UV refusal; a CLI without --prepass on that command)."""
    if mode == "off":
        return ""
    if box not in PREPASS_BOXES:
        return f"{box} has no pre-pass"
    if box in ("decimate", "clean") and keep_uvs:
        return PREPASS_KEEP_UV_REFUSAL
    if not cli_supports:
        return f"this CLI has no --prepass on `{box}` (FYM-P5 adds it to quad / voxel / clean)"
    return ""


def route_supports_consolidate(root: str | Path | None) -> bool:
    """scripts/router/route.py takes `--consolidate` (FYM-R5)?"""
    if not root:
        return False
    p = Path(root) / ROUTE_PY
    try:
        return '"--consolidate"' in p.read_text(encoding="utf-8")
    except OSError:
        return False


def route_supports_inner_parts(root: str | Path | None) -> bool:
    """scripts/router/route.py takes `--inner-parts keep|drop` (FYM-K1)?"""
    if not root:
        return False
    try:
        return '"--inner-parts"' in (Path(root) / ROUTE_PY).read_text(encoding="utf-8")
    except OSError:
        return False


def inner_parts_flag(value: str | None) -> str | None:
    """FYM-K1: the panel's 'Inner parts' value -> route.py's `--inner-parts` value (None = no flag: by target)."""
    if value is None:
        return None
    v = str(value).upper()
    if v not in INNER_PARTS_VALUES:
        raise ValueError(f"inner parts must be one of {', '.join(INNER_PARTS_VALUES)}, got '{value}'")
    return {"TARGET": None, "KEEP": "keep", "DROP": "drop"}[v]


def clean_inner_parts_params(value: str | None) -> dict[str, Any]:
    """FYM-K1: the clean.t210 params of the panel's 'Inner parts' value: DROP = {"inner_parts": "drop"}; TARGET and
    KEEP = {} (clean keeps deliberate inner parts by default; clean has no target)."""
    return {"inner_parts": "drop"} if inner_parts_flag(value) == "drop" else {}


def route_supports_consolidate_on(root: str | Path | None) -> bool:
    """scripts/router/route.py takes `--consolidate on` and `--consolidate-rule` (FYM-R6)?"""
    if not root:
        return False
    try:
        return '"--consolidate-rule"' in (Path(root) / ROUTE_PY).read_text(encoding="utf-8")
    except OSError:
        return False


def keep_uv_floor(doc: dict[str, Any] | None) -> dict[str, Any] | None:
    """The first `keep_uv_floor` record of a report (FYM-A15: present only when a keep-UV decimation missed its
    budget): {layout_floor_faces, lock_floor_faces, cause, message, charts, ...}."""
    def walk(o):
        if isinstance(o, dict):
            if isinstance(o.get("keep_uv_floor"), dict):
                return o["keep_uv_floor"]
            for v in o.values():
                r = walk(v)
                if r is not None:
                    return r
        elif isinstance(o, list):
            for v in o:
                r = walk(v)
                if r is not None:
                    return r
        return None
    return walk(doc) if doc else None


def keep_uv_floor_line(floor: dict[str, Any] | None, asked: int | None = None, got: int | None = None) -> str:
    """'keep-UV floor 1,234 faces (cause: uv_layout; 96 charts); asked 500, got 1,301' or ''."""
    if not floor:
        return ""
    lay, lock = floor.get("layout_floor_faces"), floor.get("lock_floor_faces")
    fl = max(int(x) for x in (lay, lock) if isinstance(x, (int, float))) if any(
        isinstance(x, (int, float)) for x in (lay, lock)) else None
    s = "keep-UV floor" + (f" {fl:,} faces" if fl is not None else "")
    s += f" (cause: {floor.get('cause', '?')}"
    if floor.get("charts") is not None:
        s += f"; {int(floor['charts']):,} charts"
    s += ")"
    if asked is not None and got is not None:
        s += f"; asked {int(asked):,}, got {int(got):,}"
    return s


def mesh_file_faces(path: str | Path, max_scan_bytes: int = 8 << 30) -> tuple[int | None, str]:
    """(faces, how) of a mesh file without loading it into Blender: PLY header `element face N`; glTF / GLB index
    accessor counts / 3 (triangles); OBJ: count lines starting with 'f ' (a byte scan, ~1 s per GB). (None, why)."""
    p = Path(path)
    ext = p.suffix.lower()
    try:
        if ext == ".ply":
            with open(p, "rb") as fh:
                for _ in range(200):
                    line = fh.readline()
                    if not line:
                        break
                    t = line.split()
                    if len(t) >= 3 and t[0] == b"element" and t[1] == b"face":
                        return int(t[2]), "PLY header"
                    if line.strip() == b"end_header":
                        break
            return None, "no 'element face' in the PLY header"
        if ext in (".glb", ".gltf"):
            doc = _gltf_json(p)
            tris = 0
            for m in doc.get("meshes") or []:
                for pr in m.get("primitives") or []:
                    if pr.get("mode", 4) != 4:
                        continue
                    if "indices" in pr:
                        tris += int(doc["accessors"][pr["indices"]]["count"]) // 3
                    elif "POSITION" in (pr.get("attributes") or {}):
                        tris += int(doc["accessors"][pr["attributes"]["POSITION"]]["count"]) // 3
            return tris, "glTF accessors (triangles, mesh instances counted once)"
        if ext == ".obj":
            size = p.stat().st_size
            if size > max_scan_bytes:
                return None, f"OBJ larger than {max_scan_bytes >> 30} GB: not scanned"
            n, prev = 0, b"\n"
            with open(p, "rb") as fh:
                while True:
                    buf = fh.read(1 << 24)
                    if not buf:
                        break
                    n += buf.count(b"\nf ")
                    if prev == b"\n" and buf.startswith(b"f "):
                        n += 1
                    prev = buf[-1:]
            return n, "OBJ 'f' lines (polygons)"
    except (OSError, ValueError, KeyError, IndexError) as exc:
        return None, f"cannot read {p.name}: {exc}"
    return None, f"unsupported extension {ext or '(none)'} (use {', '.join(MESH_FILE_EXTS)})"


def _gltf_json(p: Path) -> dict[str, Any]:
    import struct

    with open(p, "rb") as fh:
        head = fh.read(20)
        if head[:4] == b"glTF":
            n = struct.unpack("<I", head[12:16])[0]
            return json.loads(fh.read(n))
    return json.loads(p.read_text(encoding="utf-8"))


def file_space(path: str | Path) -> str:
    """How a CLI OBJ output computed from this input file maps into Blender: glTF / OBJ files are Y-up (Blender's
    importers turn them to Z-up: 'world_obj' = swap), PLY is imported as is ('world_raw')."""
    return "world_raw" if Path(path).suffix.lower() == ".ply" else "world_obj"


def preview_cmd(cli: str, full: str, preview: str, faces: int) -> list[str]:
    """The reduced import: `fymesher decimate FULL -o PREVIEW.obj --target-faces N --allow-open` (geometry only; the
    full result stays on disk)."""
    if int(faces) < 4:
        raise ValueError(f"preview faces must be >= 4, got {faces}")
    return [cli, "decimate", str(full), "-o", str(preview), "--target-faces", str(int(faces)), "--allow-open"]


def export_fit(points: Sequence[tuple[float, float]]) -> tuple[float, float]:
    """Least-squares t = a + b * F over (faces, seconds) points -> (a, b)."""
    n = len(points)
    if n < 2:
        raise ValueError("need two points")
    mx = sum(p[0] for p in points) / n
    my = sum(p[1] for p in points) / n
    sxx = sum((p[0] - mx) ** 2 for p in points)
    b = sum((p[0] - mx) * (p[1] - my) for p in points) / sxx if sxx else 0.0
    return my - b * mx, b


# ---------------------------------------------------------------------------------------------------------------------
# FYM-BK3 Stage S7: Bake (internal) + Bake (Blender, reference)

BAKE_PY = Path("scripts") / "bake" / "bake.py"
BAKE_ENGINES = ("internal", "reference")
BAKE_BACKENDS = ("auto", "cpu", "gpu")
BAKE_NORMAL_Y = ("opengl", "directx")
# GLM-D9F (audit D9 P3-3): the panel's Margin property stores this when the user has not set a gutter; the
# command line then omits `--margin-px` so the engine applies its own default (`fymesher bake`: 16 px at
# >= 1024 px else 8, FYM-BK5; scripts/bake/bake.py: 8). bpy IntProperties cannot hold None, hence -1.
BAKE_MARGIN_DEFAULT = -1
BAKE_REFERENCE_MARGIN_DEFAULT = 8  # scripts/bake/bake.py --margin-px default
BAKE_INTERNAL_MAPS = (
    "normal", "height", "color", "basecolor", "position", "id",
    "ao", "bent_normal", "thickness", "curvature", "metalrough", "emission",
)
BAKE_REF_MAPS = ("basecolor", "normal", "ao", "metalrough", "emission")


def parse_bake_maps(text: str, *, engine: str = "internal") -> list[str]:
    """Parse comma-separated bake map names and validate against the selected baker (`internal` or `reference`)."""
    if engine not in BAKE_ENGINES:
        raise ValueError(f"bake engine must be one of {', '.join(BAKE_ENGINES)}, got '{engine}'")
    allowed = BAKE_INTERNAL_MAPS if engine == "internal" else BAKE_REF_MAPS
    out: list[str] = []
    for raw in (text or "").split(","):
        m = raw.strip().lower()
        if not m:
            continue
        if engine == "reference" and m == "color":
            m = "basecolor"
        if m not in allowed:
            if engine == "reference" and m in BAKE_INTERNAL_MAPS:
                raise ValueError(
                    f"map '{m}' is only supported by 'Bake (internal)' (Blender reference supports: "
                    f"{', '.join(BAKE_REF_MAPS)})"
                )
            raise ValueError(f"unknown bake map '{m}' (valid for {engine}: {', '.join(allowed)})")
        if m not in out:
            out.append(m)
    if not out:
        raise ValueError("give at least one map to bake (e.g. basecolor,normal,ao,metalrough)")
    return out


def _validate_bake_common(size: int, margin_px: int | None, cage: str, orm: bool, maps: Sequence[str]) -> str:
    if not 16 <= int(size) <= 16384:
        raise ValueError(f"map size must be 16..16384 px, got {size}")
    # GLM-D9F (audit D9 P3-3): None / BAKE_MARGIN_DEFAULT means "not set": the flag is omitted and each engine
    # applies its own default (`fymesher bake`: 16 px at >= 1024 px else 8, FYM-BK5; bake.py: 8).
    m = None if margin_px is None or int(margin_px) == BAKE_MARGIN_DEFAULT else int(margin_px)
    if m is not None and not 0 <= m <= 256:
        raise ValueError(f"margin must be 0..256 px, got {m}")
    c = (cage or "").strip().lower()
    if not c:
        raise ValueError("cage must be 'survey', 'auto', or a distance >= 0")
    if c not in ("survey", "auto"):
        # Python's float() also takes '1_0', unicode digits and 'infinity'; the Rust CLI's f64 parser takes none of
        # those, so only plain decimal / exponent text passes (a late CLI failure becomes an early clear error)
        if not re.fullmatch(r"\+?(\d+\.?\d*|\.\d+)([eE][+-]?\d+)?", c, re.ASCII):
            raise ValueError(f"cage must be 'survey', 'auto', or a finite number >= 0, got '{cage}'")
        try:
            v = float(c)
        except ValueError:
            raise ValueError(f"cage must be 'survey', 'auto', or a finite number >= 0, got '{cage}'") from None
        if not (v >= 0.0 and v != float("inf") and v == v):
            raise ValueError(f"cage distance must be finite and >= 0, got '{cage}'")
    if orm and not ({"ao", "metalrough"} <= set(maps)):
        raise ValueError("ORM packing requires both 'ao' and 'metalrough' in Maps")
    return c


def bake_internal_cmd(
    cli: str,
    high: str,
    low: str,
    out_dir: str,
    *,
    size: int = 1024,
    maps: Sequence[str] = ("basecolor", "normal", "ao", "metalrough", "emission"),
    margin_px: int | None = BAKE_MARGIN_DEFAULT,
    cage: str = "auto",
    rays: int = 64,
    normal_y: str = "opengl",
    backend: str = "auto",
    orm: bool = False,
    match_by_name: bool = False,
    udim: bool = False,
) -> list[str]:
    """Build `fymesher bake --high H --low L -o DIR ...` command line for `'Bake (internal)'`.

    `margin_px` None or `BAKE_MARGIN_DEFAULT` (-1, the panel default) omits `--margin-px`, so the CLI applies its
    size-dependent default (16 px at >= 1024 px, else 8; FYM-BK5)."""
    parsed_maps = parse_bake_maps(",".join(maps), engine="internal")
    c = _validate_bake_common(size, margin_px, cage, orm, parsed_maps)
    if normal_y not in BAKE_NORMAL_Y:
        raise ValueError(f"normal_y must be one of {', '.join(BAKE_NORMAL_Y)}, got '{normal_y}'")
    if backend not in BAKE_BACKENDS:
        raise ValueError(f"backend must be one of {', '.join(BAKE_BACKENDS)}, got '{backend}'")
    if not 1 <= int(rays) <= 1024:
        raise ValueError(f"rays must be 1..1024, got {rays}")
    args = [
        str(cli), "bake",
        "--high", str(high),
        "--low", str(low),
        "-o", str(out_dir),
        "--size", str(int(size)),
        "--maps", ",".join(parsed_maps),
    ]
    m = None if margin_px is None or int(margin_px) == BAKE_MARGIN_DEFAULT else int(margin_px)
    if m is not None:
        args += ["--margin-px", str(m)]
    args += [
        "--cage", c,
        "--rays", str(int(rays)),
        "--normal-y", normal_y,
        "--backend", backend,
    ]
    if orm:
        args.append("--orm")
    if match_by_name:
        args.append("--match-by-name")
    if udim:
        args.append("--udim")
    return args


def bake_reference_cmd(
    python: str,
    root: str | Path,
    high: str,
    low: str,
    out_dir: str,
    *,
    size: int = 1024,
    maps: Sequence[str] = ("basecolor", "normal", "ao", "metalrough", "emission"),
    margin_px: int | None = BAKE_MARGIN_DEFAULT,
    cage: str = "auto",
    samples: int = 16,
    orm: bool = False,
) -> list[str]:
    """Build `<python> scripts/bake/bake.py --high H --low L --out DIR ...` command line for `'Bake (Blender, reference)'`.

    `margin_px` None or `BAKE_MARGIN_DEFAULT` (-1, the panel default) omits `--margin-px`; bake.py then uses its
    own default (8 px)."""
    parsed_maps = parse_bake_maps(",".join(maps), engine="reference")
    c = _validate_bake_common(size, margin_px, cage, orm, parsed_maps)
    if c == "survey":
        c = "auto"  # scripts/bake/bake.py takes 'auto' or an explicit float distance
    m = None if margin_px is None or int(margin_px) == BAKE_MARGIN_DEFAULT else int(margin_px)
    # FYM-D9P P3-2: an unset margin still means bake.py's default (8 px), which bake.py refuses above size/4; check
    # the effective value here so the user is told before the GLB export + Blender start, not after.
    eff = BAKE_REFERENCE_MARGIN_DEFAULT if m is None else m
    if eff > int(size) // 4:
        what = "margin" if m is not None else f"default margin ({BAKE_REFERENCE_MARGIN_DEFAULT} px, none set)"
        raise ValueError(f"Blender reference {what} must be <= size/4 ({int(size) // 4}), got {eff}")
    if not 1 <= int(samples) <= 4096:
        raise ValueError(f"samples must be 1..4096, got {samples}")
    script = Path(root) / BAKE_PY
    if not script.is_file():
        raise ValueError("Bake (Blender, reference) needs a fymesher checkout with scripts/bake/bake.py")
    args = [
        str(python), str(script),
        "--high", str(high),
        "--low", str(low),
        "--out", str(out_dir),
        "--size", str(int(size)),
        "--maps", ",".join(parsed_maps),
    ]
    if m is not None:
        args += ["--margin-px", str(m)]
    args += [
        "--cage", c,
        "--samples", str(int(samples)),
    ]
    if orm:
        args.append("--orm")
    return args


def bake_material_map_slots(out_dir: str | Path, report: dict[str, Any] | None = None) -> dict[str, Any]:
    """Resolve baked PNG files + constant PBR factors in `out_dir` into a Principled BSDF material slot plan."""
    d = Path(out_dir)
    rep = report
    if rep is None and (d / "bake_report.json").is_file():
        rep = json.loads((d / "bake_report.json").read_text(encoding="utf-8"))
    rep = rep or {}
    normal_y = str(rep.get("normal_y") or "opengl").lower()
    mat_info = rep.get("material") or {}

    def pick(*names: str) -> str | None:
        for n in names:
            p = d / n
            if p.is_file():
                return str(p)
        for n in names:
            stem = Path(n).stem
            p_udim = d / f"{stem}.1001.png"
            if p_udim.is_file():
                return str(p_udim)
        return None

    bc = pick("basecolor.png", "color.png")
    nm = pick("normal.png")
    orm_path = pick("orm.png")
    mr_path = orm_path or pick("metallicRoughness.png")
    ao_path = pick("ao.png") or orm_path
    em_path = pick("emission.png")

    extra = []
    for key, fname in (
        ("height", "height.png"),
        ("bent_normal", "bent_normal.png"),
        ("thickness", "thickness.png"),
        ("curvature", "curvature.png"),
        ("position", "position.png"),
        ("id", "id.png"),
    ):
        p = pick(fname)
        if p:
            extra.append({"map": key, "path": p, "colorspace": "Non-Color"})

    return {
        "basecolor": {"path": bc, "colorspace": "sRGB"} if bc else None,
        "normal": {"path": nm, "colorspace": "Non-Color", "normal_y": normal_y} if nm else None,
        "metalrough": {"path": mr_path, "colorspace": "Non-Color", "is_orm": bool(orm_path)} if mr_path else None,
        "ao": {"path": ao_path, "colorspace": "Non-Color", "from_orm": bool(orm_path and not pick("ao.png"))}
        if ao_path else None,
        "emission": {"path": em_path, "colorspace": "sRGB"} if em_path else None,
        "extra": extra,
        "factors": {
            "metallic": mat_info.get("metallic_factor"),
            "roughness": mat_info.get("roughness_factor"),
            "emissive": mat_info.get("emissive_factor"),
            "emissive_strength": mat_info.get("emissive_strength"),
        },
    }


def bake_result_summary(report: dict[str, Any] | None, engine: str, seconds: float | None = None) -> str:
    """One-line summary of a completed internal or reference bake."""
    rep = report or {}
    maps = rep.get("maps") or {}
    sz = rep.get("size") or "?"
    secs = seconds if seconds is not None else rep.get("seconds")
    if engine == "internal":
        bu = rep.get("backend_used") or "cpu"
        ad = rep.get("adapter_name")
        tag = f"internal, {bu}" + (f" ({ad})" if ad else "")
    else:
        tag = "Blender, reference"
    first = next(iter(maps.values()), {}) if isinstance(maps, dict) else {}
    hit_pct = None
    if isinstance(first, dict):
        if first.get("hit_share") is not None:
            hit_pct = 100.0 * float(first["hit_share"])
        elif first.get("ray_miss_pct") is not None:
            hit_pct = max(0.0, 100.0 - float(first["ray_miss_pct"]))
    parts = [f"Bake ({tag}): {len(maps)} maps @ {sz} px"]
    if hit_pct is not None:
        parts.append(f"hit {hit_pct:.1f}%")
    if secs is not None:
        parts.append(f"{float(secs):.1f} s")
    return ", ".join(parts)
