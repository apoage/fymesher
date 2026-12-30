"""Tool implementations, free of any MCP import so they are unit-testable and reusable from scripts.

Every tool shells out to the `fymesher` CLI (one JSON object on stdout) so an agent's server never loads a
31 M-triangle mesh into its own process. The VLM tools are M5 stubs: they never call an online service.
Binary lookup (first existing wins): $FYMESHER_BIN, <repo>/target/release/fymesher,
$CARGO_TARGET_DIR/{release,debug}/fymesher, `fymesher` on PATH. Caution: a shared $CARGO_TARGET_DIR can serve a
stale CLI built from another worktree (orch GATE TRUST); set FYMESHER_BIN to pick a build explicitly.
"""

from __future__ import annotations

import functools
import json
import math
import os
import re
import shutil
import signal
import subprocess
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]


def _candidates() -> list[str]:
    """Where the CLI may live, in priority order (first existing wins)."""
    cands = [os.environ.get("FYMESHER_BIN"), str(REPO / "target/release/fymesher")]
    tdir = os.environ.get("CARGO_TARGET_DIR")
    if tdir:
        cands += [str(Path(tdir) / "release/fymesher"), str(Path(tdir) / "debug/fymesher")]
    cands.append(shutil.which("fymesher"))
    return [c for c in cands if c]


def _bin() -> str:
    cands = _candidates()
    for cand in cands:
        if Path(cand).exists():
            return cand
    raise FileNotFoundError(
        "fymesher CLI not found (searched: " + ", ".join(cands or ["PATH"]) +
        "): cargo build --release -p fymesher-cli, or set FYMESHER_BIN")


def _p(name: str, value: object) -> str:
    """One rule for EVERY path argument of EVERY tool (FYM-T21): it must be a str without an embedded NUL, and a
    leading `-` is neutralised by a `./` prefix (`-h` -> `./-h`, the same file) so the CLI's argument parser can
    never take a path for a flag. Anything else raises ValueError, which `_safe` turns into an `error` object."""
    if not isinstance(value, str):
        raise ValueError(f"{name}: expected a path string, got {type(value).__name__}")
    if "\x00" in value:
        raise ValueError(f"{name}: a path cannot contain a NUL byte")
    return "./" + value if value.startswith("-") else value


def _out(name: str, value: object) -> str:
    """`_p` for a path a tool WRITES (FYM-T38, audit D6 P3-9): additionally refused when any component is `..`
    (`qd/..` would write into the parent directory). Same structured `invalid argument: ...` error as the other
    refusals."""
    path = _p(name, value)
    if ".." in re.split(r"[\\/]", path):
        raise ValueError(f"{name}: an output path cannot contain a '..' component")
    return path


# Value arguments (numbers, mode, cone) are always sent as `--flag=value` (FYM-T21r): a value that legally starts
# with `-` (`--cone=-x,30`, `--ground-z=-0.5`, `--weld=-1`) can then never be read by the CLI as another flag.


def _safe(fn):
    """Tools never raise: a bad argument (ValueError / TypeError, e.g. from `_p`) becomes `{"error": ...}`."""
    @functools.wraps(fn)
    def wrapper(*a, **kw):
        try:
            return fn(*a, **kw)
        except (ValueError, TypeError) as e:
            return {"error": f"invalid argument: {e}"}
    return wrapper


# Seconds per CLI command: three times its slowest measured run scaled linearly from the 2.6 M-face test mesh to
# 31 M faces (x12), rounded up to a multiple of 300 s, at most 3600 s. Measurements: mcp/README.md.
TIMEOUTS = {
    "info": 300,
    "validate-guides": 300,
    "score": 1200,
    "visibility": 2400,
    "remesh": 3600,
    "quad": 3600,
}
TIMEOUT_ENV = "FYMESHER_MCP_TIMEOUT"
_TIMEOUT_ENV_MAX = 1_000_000  # far above any real run, far below what overflows the OS wait call


@functools.lru_cache(maxsize=None)
def _env_timeout() -> float | None:
    """$FYMESHER_MCP_TIMEOUT in seconds, read once per process; None when unset or empty."""
    raw = os.environ.get(TIMEOUT_ENV, "").strip()
    if not raw:
        return None
    try:
        value = float(raw)
    except ValueError:
        value = math.nan
    if not 0 < value <= _TIMEOUT_ENV_MAX:  # also refuses nan
        raise ValueError(f"{TIMEOUT_ENV}={raw!r}: expected a positive number of seconds, at most {_TIMEOUT_ENV_MAX}")
    return value


def _kill_and_reap(proc: subprocess.Popen) -> None:
    if os.name == "posix":
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    else:
        try:
            proc.kill()
        except ProcessLookupError:
            pass
    for stream in (proc.stdout, proc.stderr):
        if stream is not None:
            stream.close()
    proc.wait()


def _run(args: list[str], timeout: float | None = None) -> dict:
    """Run the CLI; always returns a dict (an `error` key on any failure), never raises. `timeout` defaults to
    $FYMESHER_MCP_TIMEOUT, else TIMEOUTS[the command args[0]]."""
    if timeout is None:
        try:
            timeout = _env_timeout()
        except ValueError as e:
            return {"error": str(e)}
        if timeout is None:
            timeout = TIMEOUTS[args[0]]
    try:
        proc = subprocess.Popen(
            [_bin(), *args],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            errors="replace",
            start_new_session=(os.name == "posix"),
        )
    except (ValueError, TypeError) as e:  # embedded NUL / unencodable surrogate / non-str in argv
        return {"error": f"invalid argument for the fymesher CLI: {e}"}
    except FileNotFoundError as e:
        return {"error": str(e)}
    except OSError as e:
        return {"error": f"cannot run fymesher CLI: {e}"}
    with proc:
        try:
            stdout, stderr = proc.communicate(timeout=timeout)
        except subprocess.TimeoutExpired:
            _kill_and_reap(proc)
            return {"error": f"fymesher CLI timed out after {timeout:g}s (set {TIMEOUT_ENV} to allow longer)"}
        except BaseException:
            _kill_and_reap(proc)
            raise
    try:
        out = json.loads(stdout)
        if not isinstance(out, dict):
            out = {"result": out}
    except json.JSONDecodeError:
        out = {"error": stderr.strip() or stdout.strip() or f"exit {proc.returncode}"}
    if proc.returncode != 0 and "error" not in out:
        out["error"] = stderr.strip() or f"exit {proc.returncode}"
    return out


@_safe
def remesh(input_path: str, output_path: str, target_faces: int | None = None, target_edge: float | None = None,
           guides_path: str | None = None, feature_angle: float = 35.0, mode: str = "tri", weld: float = 0.0) -> dict:
    # quad modes ignore --feature-angle / --weld; since T15b the CLI warns on stderr whenever such a flag is typed, even at its default value, and stderr is dropped on success: send them in tri mode only
    if mode in ("quad", "quad-dominant") and target_faces is None:
        return {"error": f"mode={mode!r} needs the target_faces parameter (triangle budget); target_edge is not used in quad modes"}
    args = ["remesh", _p("input_path", input_path), "-o", _out("output_path", output_path)]
    if mode not in ("quad", "quad-dominant"):
        args += [f"--feature-angle={feature_angle}"]
    args += [f"--mode={mode}"]
    if mode not in ("quad", "quad-dominant"):
        args += [f"--weld={weld}"]
    if mode in ("quad", "quad-dominant"):
        # quad modes ignore --target-edge and require --target-faces: never send target_edge there
        if target_faces is not None:
            args += [f"--target-faces={target_faces}"]
    elif target_edge is not None:
        args += [f"--target-edge={target_edge}"]
    elif target_faces is not None:
        args += [f"--target-faces={target_faces}"]
    if guides_path is not None:
        args += ["--guides", _p("guides_path", guides_path)]
    return _run(args)


@_safe
def quad(input_path: str, out_dir: str, budgets: list[int], mode: str = "quad-dominant",
         integer_solver: str = "greedy", guides_path: str | None = None) -> dict:
    """Quad LODs (`fymesher quad`, route A): one LOD per triangle budget into the directory `out_dir`
    (lod<k>_v01.glb, lod<k>_quads_v01.obj, quad_report.json). mode = quad | quad-dominant; integer_solver =
    greedy (default, legacy) | flow (QuadriFlow-style max-flow integer solver); guides_path = M4 guide file."""
    if mode not in ("quad", "quad-dominant"):
        return {"error": f"mode {mode!r}: quad | quad-dominant"}
    if integer_solver not in ("greedy", "flow"):
        return {"error": f"integer_solver {integer_solver!r}: greedy | flow"}
    if not isinstance(budgets, (list, tuple)) or not budgets or not all(
            isinstance(b, int) and not isinstance(b, bool) and b >= 1 for b in budgets):
        return {"error": "budgets: expected a non-empty list of triangle budgets, each an integer >= 1, e.g. [5000, 2000]"}
    args = ["quad", _p("input_path", input_path), "--out", _out("out_dir", out_dir),
            "--budgets=" + ",".join(str(b) for b in budgets), f"--mode={mode}",
            "--params=" + json.dumps({"integer_solver": integer_solver})]
    if guides_path is not None:
        args += ["--guides", _p("guides_path", guides_path)]
    return _run(args)


@_safe
def info(input_path: str, weld: float = 0.0) -> dict:
    return _run(["info", _p("input_path", input_path), f"--weld={weld}"])


@_safe
def score(reference_path: str, candidate_path: str, weld: float = 0.0) -> dict:
    return _run(["score", _p("reference_path", reference_path), _p("candidate_path", candidate_path), f"--weld={weld}"])


@_safe
def validate_guides(guides_path: str) -> dict:
    return _run(["validate-guides", _p("guides_path", guides_path)])


@_safe
def visibility(input_path: str, dirs: int = 64, cone: str | None = None, ground_z: float | None = None,
               weld: float = 0.0, scores_path: str | None = None, glb_path: str | None = None) -> dict:
    """Per-face visibility and the mesh's hidden share (`fymesher visibility`, docs/API.md section 2): the CLI's JSON
    (hidden_share, directions, params, ...). cone = "AXIS,DEG" (e.g. "z,60"); ground_z = faces on z = Z score 0.
    scores_path (.json) / glb_path (.glb) must differ from the input and from each other: the CLI refuses otherwise."""
    args = ["visibility", _p("input_path", input_path), f"--dirs={dirs}", f"--weld={weld}"]
    if cone is not None:
        args += [f"--cone={cone}"]
    if ground_z is not None:
        args += [f"--ground-z={ground_z}"]
    if scores_path is not None:
        args += ["--scores", _out("scores_path", scores_path)]
    if glb_path is not None:
        args += ["--glb", _out("glb_path", glb_path)]
    return _run(args)


@_safe
def render_views(input_path: str, out_dir: str, views: int = 6) -> dict:
    """M5: render `views` orthographic/turntable images with per-pixel surface ids (Blender, CPU Cycles or a
    Rust rasteriser) so a VLM's 2D strokes can be projected back onto the surface."""
    return {"error": "not implemented (M5)", "planned": {"input": input_path, "out_dir": out_dir, "views": views}}


@_safe
def propose_guides(input_path: str, views_dir: str, model: str = "local", brief: str = "") -> dict:
    """M5: ask a vision-language model for guide strokes / loops / density on the rendered views, project them
    onto the surface, return a guide file marked `source: vlm` for human review in Blender."""
    return {"error": "not implemented (M5)", "planned": {"input": input_path, "views": views_dir, "model": model}}
