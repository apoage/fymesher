#!/usr/bin/env python3
"""FYM-LOD1: ONE command that turns a textured .glb into a game-ready LOD chain.

FYM-IO1: the input may also be .gltf (with its external .bin / images), .obj (+ .mtl) or .ply, i.e. what the fymesher
CLI reads: such an input is first converted by the CLI itself (`fymesher run <load raw + save input.glb> IN
--attributes`: geometry, UVs, normals, colours, materials and textures carried, external files resolved under the CLI's
path rules, images embedded) to work/input.glb, and the chain runs on that file; LOD0.glb is then that converted copy.

    python3 scripts/lod/make_lods.py --in model.glb --out DIR [--lods 50,25,10,4 | --faces 20000,8000,2000]
        [--route auto|keep-uv|bake|best|aggressive] [--tex 1024] [--fymesher BIN] [--sheet] [--force]
        [--tree recipes/tree/lod_tree.json] [--k 3] [--score-python python3]
        [--inner-parts keep|drop|keep,keep,drop,drop|drop-from:N] [--source auto|generated|authored]

Per LOD two candidates exist:
  keep-uv  `fymesher run` (weld + decimate.qem, attributes.seam_mode slide, --attributes): the original UVs and
           textures are kept (the input's materials are copied into the output GLB by name: glb_tools.py).
  bake     geometry from scripts/router/route.py (arbiter, k = 3; exit 3 -> `fymesher decimate --target-faces N`),
           then scripts/bake/bake.py --unwrap smart --size <--tex>: new UVs + one PBR material.
FYM-K1 / FYM-K1v inner parts: `--inner-parts` accepts `keep`, `drop`, a comma list as long as the chain
(`keep,keep,drop,drop`), or `drop-from:N` (LOD N and higher drop, e.g. `drop-from:3`). The policy (resolve_inner_parts)
is: explicit --inner-parts > --source hint (generated: drop, authored: keep) > the resolved route's default (aggressive:
drop) > keep; it is resolved on its own, not taken from an explicit --route, so `--source authored --route aggressive`
resolves to keep, and so does `--source generated --inner-parts keep`. The per-LOD policy is a REQUEST: it is passed
to route.py for the bake geometry (to aggressive.py on --route aggressive); keep-uv (weld + decimate.qem) is not given
it. If route.py fails or writes no routed mesh, the bake falls back to `fymesher decimate`, which is not given the
policy either. lods.json records
the spec, `inner_parts_per_lod` and per-LOD `inner_parts` (the policy, not the result); for a bake LOD it also copies
the router's `inner_parts` {policy, outcome} when route.py left a readable route.json (an absent or unreadable file
records nothing; a drop is not checked: outcome `not_checked` or null), so neither a realised deletion nor a router
report is guaranteed.
--route auto (default) runs keep-uv first (seconds), then walks the rule file (recipes/tree/lod_tree.json: first matching
rule wins) and runs the bake only when a rule picks it; keep-uv / bake force one route; best runs both and keeps the
one with the better cheap score (no Blender: cheap_score.py `splat_psnr`, an unlit point-splat 'render' of both meshes
with their own materials in 6 views; a candidate that misses the budget by > 2 % loses to one that reaches it). If the picked candidate fails, the
other one is used (reason 'fallback').
--reduce-first N|off (FYM-LOD351, default off; a big original): the input is first decimated to N faces (`fymesher
decimate IN --target-faces N --prepass auto`, once, work/reduced.glb); every geometry step reads that mesh and every bake
takes its colours from the ORIGINAL. The reduced mesh has no textures, so only the bake routes apply: --route auto
becomes bake, keep-uv / best are refused; so is an input without a base-colour texture, and N at or below the largest LOD
budget. Budgets and LOD0 still refer to the original. N at or above the input's faces changes nothing. Above 4,000,000
input faces without the option one line on stderr names it; nothing is switched on by itself.
--route aggressive (FYM-KL1; generated props, far LODs): geometry only, the input's UVs are thrown away on purpose: weld by
position + clean with the hidden / inner parts dropped and the outer skin closed (`fymesher clean --params {"close":
"outer"}`, once per input) -> decimate to the budget (handle-closed working copy, then voxel, when a plain decimation
stalls) -> `fymesher uv` -> bake.py from the ORIGINAL (cage measured on double-walled sources). aggressive.py.
--source (FYM-KL2): generated = --route aggressive + inner parts drop (explicit --route / --inner-parts win; route.py
gets --source generated when the bake route runs); authored = --route auto + inner parts keep; auto (default) =
unchanged, prints 'looks generated: try --source generated' when the router's generated signal fired. --route
aggressive without --source generated first checks the clean skin against the input (aggressive.guard: silhouette IoU
min >= 0.9 and bbox diagonal ratio >= 0.9, `fymesher bench-score`) and refuses (exit 2, one line) an authored
multi-part asset whose visible parts it would drop.

Outputs in DIR: LOD0.glb (a byte COPY of a .glb input; else the converted input), LOD1.glb .. LODn.glb, lods.json (schema fymesher.lods/1: per LOD
route, faces, target, reached, seconds, texture bytes, the rule and the facts it read, the candidates' reports),
work/ (the candidates' intermediate files and reports), sheet.png with --sheet (one Blender run).
Refusals (exit 2, one line, nothing written): input missing / not a regular .glb / .gltf / .obj / .ply file, or one
the CLI cannot read; --out equal to the input, a
symlink, an existing non-directory, or inside a git work tree / the repository; an output file that exists (unless
--force) or is a symlink; bad --lods / --faces / --tex / --k. Exit 1: a LOD for which no candidate produced a mesh,
or the fymesher binary is missing. Exit 4 (FYM-KL1, FYM-BH1: was 3; 4 is the CLI's EXIT_BUDGET_MISSED): every LOD file
was written but at least one LOD missed its budget by more than 2 % (`reached: false` in lods.json); never exit 0 with
a missed budget unless --allow-over-budget (exit 0, a `warning:` line, lods.json unchanged). A CLI step that exits 4
(written, over its budget) is read like exit 0: its mesh is a candidate and `reached` decides.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, Callable

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
for _p in (HERE, REPO / "scripts" / "bake", REPO / "scripts" / "bench"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
if str(REPO / "scripts") not in sys.path:
    sys.path.append(str(REPO / "scripts"))

import aggressive  # noqa: E402
import fym_process  # noqa: E402
import glb_tools  # noqa: E402
import model_probe  # noqa: E402

SCHEMA = "fymesher.lods/1"
TREE_SCHEMA = "fymesher.lod_tree/1"
DEFAULT_TREE = REPO / "recipes" / "tree" / "lod_tree.json"
ROUTES = ("auto", "keep-uv", "bake", "best", "aggressive")
# FYM-KL2: `--source auto|generated|authored` keeps the default conservative and allows aggressive cleanup for generated inputs.
# Precedence: explicit switch > source hint > route default > default. generated = --route aggressive
# (weld, inner parts drop, consolidation, outer skin closed, decimate, new UVs, bake) unless --route is given, inner
# parts drop unless --inner-parts is given, and route.py gets `--source generated` when the bake route runs; authored =
# the conservative line: --route auto, inner parts keep, and the aggressive route's authored-asset guard stays on;
# auto (default) = unchanged; it prints SOURCE_ADVICE when the router's generated signal fired on a bake LOD.
SOURCES = ("auto", "generated", "authored")
SOURCE_ADVICE = "looks generated: try --source generated"
INNER_PARTS = ("keep", "drop")  # FYM-K1: route.py --inner-parts
# FYM-IO1: what the fymesher CLI loads (`fymesher run --attributes`); anything but .glb is converted to .glb first
INPUT_SUFFIXES = (".glb", ".gltf", ".obj", ".ply")
CONVERT_RECIPE = {"recipe": 1, "id": "lod_convert_input", "load": {"weld": {"mode": "raw"}},
                  "steps": [{"do": "save", "id": "save", "path": "input.glb"}]}
BUDGET_TOL_PCT = 2.0
EXIT_OK, EXIT_FAIL, EXIT_REFUSED, EXIT_MISSED = 0, 1, 2, 4
CLI_WRITTEN = (0, 4)  # FYM-BH1: the CLI wrote its output (4 = EXIT_BUDGET_MISSED: over its budget; `reached` decides)
CLEAN_PARAMS = {"weld": 1e-7, "min_escapes": 0, "strip": False, "strip_after_seal": False, "repair_k3": False,
                "repair_partner": False, "repair_patches": False, "fix_nonmanifold": False, "fix_orientation": False,
                "seal": False, "passes": 1}
OPS: dict[str, Callable[[Any, Any], bool]] = {
    "<": lambda a, b: a < b, "<=": lambda a, b: a <= b, ">": lambda a, b: a > b, ">=": lambda a, b: a >= b,
    "==": lambda a, b: a == b, "!=": lambda a, b: a != b,
}


BIG_INPUT_FACES = 4_000_000  # FYM-LOD351: above this, a run without --reduce-first names the option (nothing else)


class Refused(Exception):
    """One-line refusal (exit 2)."""


class _Terminated(BaseException):
    def __init__(self, signum: int):
        super().__init__(signum)
        self.signum = signum


_ACTIVE_PROC: subprocess.Popen | None = None
_HOLD_SIGNALS = False  # True while a child is being started or stopped: main()'s handler then only records the signal
_HELD_SIGNAL: int | None = None
_PENDING_TMPS: list[Path] = []


def _descendant_pids(root_pid: int) -> list[int]:
    children: dict[int, list[int]] = {}
    try:
        entries = os.listdir("/proc")
    except OSError:
        return [root_pid]
    for name in entries:
        if not name.isdigit():
            continue
        pid = int(name)
        try:
            stat_txt = Path(f"/proc/{pid}/stat").read_text()
            rparen = stat_txt.rfind(")")
            if rparen < 0:
                continue
            ppid = int(stat_txt[rparen + 2:].split()[1])
            children.setdefault(ppid, []).append(pid)
        except (OSError, ValueError, IndexError):
            continue
    out, stack, seen = [], [root_pid], set()
    while stack:
        cur = stack.pop()
        if cur in seen:
            continue
        seen.add(cur)
        out.append(cur)
        stack.extend(children.get(cur, ()))
    return out


def _pid_alive(pid: int) -> bool:
    """True while `pid` can still run code. `os.kill(pid, 0)` also succeeds on a killed process its parent has not
    reaped yet (a zombie), so on Linux the state in `/proc/<pid>/stat` decides; if it is missing, unreadable or
    not understood, and on other systems, the `os.kill(pid, 0)` probe decides."""
    if sys.platform.startswith("linux"):
        try:
            stat = Path(f"/proc/{pid}/stat").read_bytes()
            fields = stat[stat.rindex(b")") + 1:].split()  # the name before ")" may hold spaces and ")"
            state, num_threads = fields[0], int(fields[17])
        except (OSError, ValueError, IndexError):
            pass
        else:
            if state == b"Z":
                return num_threads > 1  # the main thread has exited, but other threads may still run
            if state in (b"R", b"S", b"D", b"T", b"t", b"I"):
                return True
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    return True


def _kill_proc_tree(proc: subprocess.Popen | None) -> bool:
    """Stop `proc` and everything it left running, also if `proc` itself has already exited. False = not proven clean."""
    global _HOLD_SIGNALS
    if proc is None:
        return True
    held_before, _HOLD_SIGNALS = _HOLD_SIGNALS, True  # a second signal must not cut the cleanup short
    try:
        clean = fym_process.terminate(proc, _descendant_pids, _pid_alive)
    finally:
        _HOLD_SIGNALS = held_before
    if not clean:
        print("make_lods: warning: could not confirm that every child process has ended", file=sys.stderr)
    return clean


# ------------------------------------------------------------------ arguments / targets
def _check_inner_parts_syntax(spec: str) -> str:
    """Validate `--inner-parts` syntax (before knowing the chain length): keep | drop | drop-from:N | comma list."""
    s = (spec or "").strip()
    if s in INNER_PARTS:
        return s
    if s.startswith("drop-from:"):
        raw = s[len("drop-from:"):].strip()
        try:
            n = int(raw)
        except ValueError:
            raise Refused(f"--inner-parts: drop-from:N needs an integer N >= 1 (got {raw!r})") from None
        if n < 1 or n > 16:
            raise Refused(f"--inner-parts: drop-from:N needs N in 1..16 (got {n})")
        return f"drop-from:{n}"
    if "," in s:
        toks = [t.strip() for t in s.split(",")]
        for t in toks:
            if t not in INNER_PARTS:
                raise Refused(f"--inner-parts: each comma-separated entry must be keep or drop (got {t!r})")
        if not 1 <= len(toks) <= 16:
            raise Refused("--inner-parts: give 1..16 comma-separated entries")
        return ",".join(toks)
    raise Refused(f"--inner-parts: expected keep, drop, drop-from:N, or a comma list of keep|drop (got {spec!r})")


def _reduce_first_arg(spec: str) -> int | str:
    if spec.strip() == "off":
        return "off"
    try:
        n = int(spec)
    except ValueError:
        n = 0
    if not 8 <= n <= 10**8:
        raise argparse.ArgumentTypeError(f"--reduce-first: expected off or a face count 8..100000000 (got {spec!r})")
    return n


def _inner_parts_arg(spec: str) -> str:
    try:
        return _check_inner_parts_syntax(spec)
    except Refused as e:
        raise argparse.ArgumentTypeError(str(e)) from None


def _source_kw(a: argparse.Namespace) -> dict:
    """run_bake's `source` keyword only when a hint was given (auto: the call before KL2)."""
    return {"source": a.source} if a.source != "auto" else {}


def resolve_route(a: argparse.Namespace) -> str:
    """FYM-KL2: explicit --route > --source hint (generated: aggressive) > auto."""
    if getattr(a, "route", None) is not None:
        return a.route
    return "aggressive" if getattr(a, "source", "auto") == "generated" else "auto"


def resolve_inner_parts(a: argparse.Namespace) -> str:
    """FYM-K1 / FYM-KL2: explicit --inner-parts > --source hint (generated: drop, authored: keep) > the route's default
    (aggressive: drop) > keep (K1 default)."""
    if a.inner_parts is not None:
        return a.inner_parts
    src = getattr(a, "source", "auto")
    if src in ("generated", "authored"):
        return "drop" if src == "generated" else "keep"
    return "drop" if resolve_route(a) == "aggressive" else "keep"


def parse_inner_parts(spec: str, n_lods: int) -> list[str]:
    """FYM-K1v: resolve `--inner-parts` against `n_lods` (LOD1..LODn) -> list of 'keep'|'drop' of length `n_lods`."""
    if n_lods < 1:
        raise Refused("--inner-parts: chain must have at least 1 LOD")
    s = _check_inner_parts_syntax(spec)
    if s in INNER_PARTS:
        return [s] * n_lods
    if s.startswith("drop-from:"):
        n = int(s[len("drop-from:"):])
        if n > n_lods:
            raise Refused(f"--inner-parts: drop-from:{n} exceeds the chain's {n_lods} LOD(s) (LOD1..LOD{n_lods})")
        return ["drop" if idx >= n else "keep" for idx in range(1, n_lods + 1)]
    toks = [t.strip() for t in s.split(",")]
    if len(toks) != n_lods:
        raise Refused(f"--inner-parts: expected {n_lods} comma-separated values for {n_lods} LODs, got {len(toks)} ({spec!r})")
    return toks


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="make_lods.py", description=__doc__.split("\n\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter,
                                 epilog="Rule file: recipes/tree/lod_tree.json; README: scripts/lod/README.md")
    ap.add_argument("--in", dest="inp", required=True, type=Path,
                    help="textured input model (.glb; .gltf / .obj / .ply are converted to .glb by the CLI first)")
    ap.add_argument("--out", required=True, type=Path, help="output directory (outside any git work tree)")
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--lods", default=None, help="LOD budgets in %% of the input faces (default 50,25,10,4)")
    g.add_argument("--faces", default=None, help="LOD budgets as absolute face counts, e.g. 20000,8000,2000")
    seams = ap.add_mutually_exclusive_group()
    seams.add_argument("--textured", action="store_true",
                       help="Use keep-uv with adaptive texture weights and seam retry (requires UV0)")
    seams.add_argument("--relax-seams", action="store_true",
                       help="Use keep-uv with free seams and soft normal creases (requires UV0); small charts may "
                            "vanish and textures may stretch")
    ap.add_argument("--route", choices=ROUTES, default=None,
                    help="auto (rule file), keep-uv, bake, best, aggressive (generated props: weld + drop inner parts + "
                         "close + decimate + new UVs + bake; default auto, aggressive with --source generated)")
    ap.add_argument("--source", choices=SOURCES, default="auto",
                    help="FYM-KL2: where the model came from. generated = handle it aggressively (--route aggressive, "
                         "inner parts drop; explicit --route / --inner-parts win); authored = the conservative line "
                         "(--route auto, inner parts keep); auto (default) = unchanged, prints '%s' when the router's "
                         "generated signal fired. --route aggressive refuses (exit 2) an input whose clean skin loses "
                         "visible parts unless --source generated" % SOURCE_ADVICE)
    ap.add_argument("--outline-fallback", action="store_true",
                    help="Bake: when no router candidate passes, compare a softer crease weight with fold guards "
                         "against plain decimation before baking. Extra geometry scoring, no second bake.")
    ap.add_argument("--guard-folds", action="store_true",
                    help="Aggressive route: pass --guard-folds to each decimate call, including --reduce-first; "
                         "may miss budgets. Does not affect voxel remeshing.")
    ap.add_argument("--close-reject-crossings", action="store_true",
                    help="Aggressive route: undo a forced close with surviving fill crossings. May leave an open skin.")
    ap.add_argument("--solid", action="store_true",
                    help="With --source generated: voxelize a hollow solid body before decimation for every LOD. "
                         "Can fill intentional openings; do not use on bowls or thin sheets.")
    ap.add_argument("--reduce-first", type=_reduce_first_arg, default="off", metavar="N|off",
                    help="FYM-LOD351: for a big original, decimate it to N faces first, run the geometry steps on that "
                         "and bake from the original (bake routes only: auto becomes bake; keep-uv / best refused; "
                         "default off)")
    ap.add_argument("--functions", default=None, metavar="PYTHON",
                    help="--route aggressive only (opt-in): try the function search (scripts/structure/run.py, "
                         "+brep_patches) per LOD with this python (needs numpy, scipy, trimesh, manifold3d); kept only "
                         "when watertight, within the budget and not worse on visible error")
    ap.add_argument("--tex", type=int, default=1024, help="bake texture size in px (64..8192, default 1024)")
    ap.add_argument("--fymesher", default=os.environ.get("FYMESHER_BIN", ""), help="CLI binary (default $FYMESHER_BIN)")
    ap.add_argument("--tree", type=Path, default=DEFAULT_TREE, help="rule file (default recipes/tree/lod_tree.json)")
    ap.add_argument("--k", type=int, default=3, help="router arbiter candidates (1..8, default 3)")
    ap.add_argument("--sheet", action="store_true", help="render a contact sheet DIR/sheet.png (one Blender run)")
    ap.add_argument("--force", action="store_true", help="overwrite the outputs of an earlier run in DIR")
    ap.add_argument("--allow-over-budget", action="store_true",
                    help="exit 0 instead of 4 when a LOD misses its budget by more than 2 %% (lods.json still says so)")
    ap.add_argument("--score-python", default=os.environ.get("FYMESHER_SCORE_PYTHON", "python3"),
                    help="python with numpy + scipy + PIL for the cheap score (--route best; default python3)")
    ap.add_argument("--time-cap-s", type=float, default=600.0, help="router time cap per LOD (default 600)")
    ap.add_argument("--inner-parts", type=_inner_parts_arg, default=None,
                    metavar="keep|drop|LIST|drop-from:N",
                    help="FYM-K1 / FYM-K1v: deliberate inner parts (a bulb, a liquid) in the bake route's geometry: "
                         "keep (default for all LODs; drop on --route aggressive), drop (the router's aggressive result), a "
                         "comma list as long as the chain (e.g. keep,keep,drop,drop), or drop-from:N (LOD N and higher "
                         "drop)")
    ap.add_argument("--progress", default=None, metavar="stderr|fd:N|PATH",
                    help="FYM-P1: progress events (JSON lines, docs/API.md, FYM-P1 additions): one stage per LOD, the CLI "
                         "calls' events forwarded as the stage fraction")
    return ap


def parse_list(text: str, what: str, lo: float, hi: float, as_int: bool) -> list:
    vals = []
    for tok in text.split(","):
        tok = tok.strip()
        try:
            v = int(tok) if as_int else float(tok)
        except ValueError:
            raise Refused(f"{what}: {tok!r} is not a number") from None
        if not lo <= v <= hi:
            raise Refused(f"{what}: {tok} outside {lo:g}..{hi:g}")
        vals.append(v)
    if not vals or len(vals) > 16:
        raise Refused(f"{what}: give 1..16 values")
    if len(set(vals)) != len(vals) or sorted(vals, reverse=True) != vals:
        raise Refused(f"{what}: values must be distinct and decreasing (LOD1 is the largest)")
    return vals


def lod_targets(faces_in: int, lods: str | None, faces: str | None) -> list[dict]:
    """[{name, target, ratio, pct}] for LOD1..n (LOD0 is the input)."""
    out = []
    if faces is not None:
        for i, f in enumerate(parse_list(faces, "--faces", 4, 10**8, True), 1):
            if f >= faces_in:
                raise Refused(f"--faces: {f} is not below the input's {faces_in} faces")
            out.append({"name": f"LOD{i}", "target": f, "ratio": round(f / faces_in, 6), "pct": None})
    else:
        for i, p in enumerate(parse_list(lods or "50,25,10,4", "--lods", 0.01, 99.99, False), 1):
            t = max(4, int(faces_in * p / 100))
            out.append({"name": f"LOD{i}", "target": t, "ratio": round(t / faces_in, 6), "pct": p})
    return out


# ------------------------------------------------------------------ rule file
def load_tree(path: Path) -> dict:
    try:
        tree = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        raise Refused(f"rule file {path}: cannot be read ({type(e).__name__})") from None
    if tree.get("schema") != TREE_SCHEMA or not isinstance(tree.get("rules"), list) or "default" not in tree:
        raise Refused(f"rule file {path}: not a {TREE_SCHEMA} file")
    if not isinstance(tree.get("after_bake", []), list):
        raise Refused(f"rule file {path}: 'after_bake' must be a list")
    for r in tree["rules"] + tree.get("after_bake", []):
        if r.get("pick") not in ("keep-uv", "bake") or not r.get("all"):
            raise Refused(f"rule file {path}: rule {r.get('id')!r} needs 'all' tests and pick keep-uv|bake")
        for t in r["all"]:
            if t.get("op") not in OPS or "prop" not in t:
                raise Refused(f"rule file {path}: rule {r.get('id')!r} has a bad test {t}")
    return tree


def evaluate_rules(tree: dict, facts: dict, key: str = "rules") -> dict | None:
    """First matching rule of tree[key] wins. A test on a fact that is missing (None) does not match.
    key 'rules' falls back to tree['default']; key 'after_bake' returns None when nothing matches."""
    for r in tree.get(key, []):
        tests = []
        ok = True
        for t in r["all"]:
            v = facts.get(t["prop"])
            hit = v is not None and OPS[t["op"]](v, t["value"])
            tests.append({"prop": t["prop"], "op": t["op"], "value": t["value"], "measured": v, "hit": hit})
            ok = ok and hit
        if ok:
            return {"id": r["id"], "pick": r["pick"], "why": r.get("why", ""), "tests": tests}
    if key != "rules":
        return None
    d = tree["default"]
    return {"id": d["id"], "pick": d["pick"], "why": d.get("why", ""), "tests": []}


def input_facts(probe: dict) -> dict:
    return {"bake_possible": bool(probe.get("has_uv") and probe.get("base_color_texture")),
            "unbaked_features": bool(probe.get("unbaked_features"))}


def lod_facts(base: dict, lod: dict, keep: dict | None, tex: int = 1024) -> dict:
    f = dict(base)
    f["ratio"] = lod["ratio"]
    f["keep_uv_ok"] = bool(keep and keep.get("ok"))
    f["keep_uv_missed_pct"] = keep.get("missed_pct") if keep and keep.get("ok") else None
    target = lod.get("target")
    f["bake_texels_per_tri"] = round((tex * tex) / target, 3) if target else None
    return f


def add_bake_facts(facts: dict, bake: dict | None) -> dict:
    f = dict(facts)
    f["bake_ok"] = bool(bake and bake.get("ok"))
    f["bake_missed_pct"] = bake.get("missed_pct") if bake and bake.get("ok") else None
    return f


def missed_pct(faces: int, target: int) -> float:
    return round(100.0 * (faces - target) / target, 3)


def pick_best(keep: dict | None, bake: dict | None) -> dict:
    """--route best: budget first (a candidate within 2 % beats one that misses), then the higher cheap splat_psnr
    (cheap_score.py: unlit, no Blender), ties (< 0.2 dB) -> the lower mean_vis (fymesher bench-score), then keep-uv."""
    cands = [(n, c) for n, c in (("keep-uv", keep), ("bake", bake)) if c and c.get("ok")]
    if not cands:
        return {"id": "best_none", "pick": None, "why": "no candidate produced a mesh"}
    if len(cands) == 1:
        return {"id": "best_only", "pick": cands[0][0], "why": "the other candidate failed"}
    (n1, c1), (n2, c2) = cands
    r1, r2 = c1["missed_pct"] <= BUDGET_TOL_PCT, c2["missed_pct"] <= BUDGET_TOL_PCT
    if r1 != r2:
        w = n1 if r1 else n2
        return {"id": "best_budget", "pick": w, "why": f"{w} reaches the budget (within 2 %), the other does not"}
    s1, s2 = (c1.get("cheap") or {}).get("splat_psnr"), (c2.get("cheap") or {}).get("splat_psnr")
    if s1 is not None and s2 is not None and abs(s1 - s2) >= 0.2:
        w = n1 if s1 > s2 else n2
        return {"id": "best_splat_psnr", "pick": w,
                "why": f"higher cheap splat_psnr ({s1} vs {s2} dB, keep-uv vs bake)"}
    m1, m2 = (c1.get("cheap") or {}).get("mean_vis"), (c2.get("cheap") or {}).get("mean_vis")
    if m1 is not None and m2 is not None and m1 != m2:
        w = n1 if m1 < m2 else n2
        return {"id": "best_mean_vis", "pick": w, "why": f"splat_psnr tie; lower mean_vis ({m1:.3g} vs {m2:.3g})"}
    return {"id": "best_tie", "pick": "keep-uv", "why": "cheap scores tie; keep-uv kept (no new atlas)"}


# ------------------------------------------------------------------ safety
def _git_tree_of(p: Path) -> Path | None:
    for d in (p, *p.parents):
        if (d / ".git").exists():
            return d
    return None


def output_names(n_lods: int, sheet: bool) -> list[str]:
    return [f"LOD{i}.glb" for i in range(n_lods + 1)] + ["lods.json"] + (["sheet.png"] if sheet else [])


def check_paths(inp: Path, out: Path, n_lods: int, sheet: bool, force: bool) -> tuple[Path, Path]:
    if not inp.exists():
        raise Refused(f"input not found: {inp}")
    ri = inp.resolve()
    if not ri.is_file():
        raise Refused(f"input is not a regular file: {inp}")
    if ri.suffix.lower() not in INPUT_SUFFIXES:
        raise Refused(f"input must be a .glb, .gltf, .obj or .ply file (got {ri.suffix or 'no extension'})")
    if out.is_symlink():
        raise Refused(f"--out is a symlink: {out}")
    if out.exists() and not out.is_dir():
        raise Refused(f"--out exists and is not a directory: {out}")
    ro = out.resolve()
    if ro == ri:
        raise Refused(f"--out is the input file: {out}")
    try:
        from _safety import UnsafeDest, check_output_dir
        check_output_dir(out, "--out")
    except ImportError:  # pragma: no cover - scripts/bench is part of the repo
        if _git_tree_of(ro):
            raise Refused(f"--out {ro} is inside a git work tree") from None
    except UnsafeDest as e:
        raise Refused(str(e)) from None
    names = output_names(n_lods, sheet) + ["work"]
    for nm in names:
        p = ro / nm
        if p.is_symlink():
            raise Refused(f"output path is a symlink: {p}")
        if p.exists() and not force:
            raise Refused(f"output exists: {p} (pass --force to overwrite)")
        if p.exists() and nm != "work" and not p.is_file():
            raise Refused(f"output path exists and is not a regular file: {p}")
        if p.exists() and p.resolve() == ri:
            raise Refused(f"output path is the input file: {p}")
    return ri, ro


# ------------------------------------------------------------------ candidates
def _run(cmd: list[str], timeout: int, cwd: Path | None = None) -> tuple[int, str, str, float]:
    """(exit code, stdout, stderr, seconds). After `timeout` s everything the command left running is stopped (SIGTERM
    first, so that bake.py / route.py can clean up their own children) and the code is 124, or the command's own exit
    code if it had already exited and only a leftover process held its pipes."""
    global _ACTIVE_PROC, _HOLD_SIGNALS
    t0 = time.perf_counter()
    full_cmd = [str(c) for c in cmd]
    if threading.current_thread() is threading.main_thread():
        fym_process.ensure_sigchld_default()  # FYM-FIX211: also for a caller that did not come through main()
    proc: subprocess.Popen | None = None
    try:
        _HOLD_SIGNALS = True  # a cancel inside Popen would lose the handle of a child that already runs
        try:
            proc = fym_process.spawn(
                full_cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                text=True, stdin=subprocess.DEVNULL, cwd=cwd,
            )
            _ACTIVE_PROC = proc
        finally:
            _HOLD_SIGNALS = False
            if _HELD_SIGNAL is not None:
                raise _Terminated(_HELD_SIGNAL)
        try:
            so, se = proc.communicate(timeout=timeout)
        except subprocess.TimeoutExpired as e:
            exited = fym_process._leader_state(proc) != "running"
            _kill_proc_tree(proc)
            if _HELD_SIGNAL is not None:  # a cancel that arrived during the cleanup
                raise _Terminated(_HELD_SIGNAL) from None
            so, se = (b.decode(errors="replace") if isinstance(b, bytes) else b or "" for b in (e.stdout, e.stderr))
            return proc.returncode if exited else 124, so, se, time.perf_counter() - t0
        return proc.returncode, so, se, time.perf_counter() - t0
    except OSError as e:
        return 127, "", str(e), time.perf_counter() - t0
    except _Terminated:
        _kill_proc_tree(proc)
        raise
    finally:
        if _ACTIVE_PROC is proc:
            _ACTIVE_PROC = None


def _last_line(s: str) -> str:
    lines = [x for x in s.strip().splitlines() if x.strip()]
    return lines[-1][:300] if lines else ""


def keep_uv_recipe(target: int, textured: bool = False, relax_seams: bool = False) -> dict:
    if textured and relax_seams:
        raise ValueError("textured and relax_seams are mutually exclusive")
    attrs = {"textured": True} if textured else {"seam_mode": "slide"}
    if relax_seams:
        attrs = {"seam_mode": "free"}
    return {"recipe": 1, "id": "lod_keep_uv", "load": {"weld": {"mode": "raw"}}, "steps": [
        {"do": "run", "id": "clean", "module": "clean.t210", "params": dict(CLEAN_PARAMS)},
        {"do": "run", "id": "decimate", "module": "decimate.qem",
         "params": {"target_faces": target, "attributes": attrs}},
        {"do": "save", "id": "save", "path": "out.glb"}]}


def run_keep_uv(cli: str, inp: Path, target: int, wd: Path, textured: bool = False, relax_seams: bool = False) -> dict:
    wd.mkdir(parents=True, exist_ok=True)
    rec = wd / "recipe.json"
    rec.write_text(json.dumps(keep_uv_recipe(target, textured, relax_seams), indent=1))
    rc, so, se, dt = _run([cli, "run", rec, inp, "-o", wd / "run", "--attributes"], 900)
    res: dict[str, Any] = {"ok": False, "seconds": round(dt, 3), "rc": rc, "command": "fymesher run recipe.json IN "
                           "-o run --attributes"}
    if rc not in CLI_WRITTEN:
        res["error"] = _last_line(se) or f"exit {rc}"
        return res
    try:
        rep = json.loads(so)
        dec = rep["decimate"][0]
        raw = wd / "run" / "out.glb"
        mesh = wd / "keep_uv.glb"
        res["transplant"] = glb_tools.transplant_materials(inp, raw, mesh)
    except (ValueError, KeyError, IndexError, OSError) as e:
        res["error"] = f"keep-uv report / transplant: {type(e).__name__}: {str(e)[:200]}"
        return res
    at = dec.get("attributes") or {}
    res.update(ok=True, mesh=str(mesh), faces=int(dec["faces_out"]), faces_in=int(dec["faces_in"]),
               missed_pct=missed_pct(int(dec["faces_out"]), target),
               report={k: at.get(k) for k in ("budget_reached", "budget_message", "seam_mode", "seam_edges_in",
                                              "seam_edges_out", "locked_junctions", "uv_flips_out", "opened_seams",
                                              "stretch_p95", "normals_opposed_out")})
    locked = (at.get("stall_edges") or {}).get("locked", 0)
    live = at.get("stall_edges_live", 0)
    if res["missed_pct"] > BUDGET_TOL_PCT and live and locked > live / 2 and at.get("stopped") == "no_legal_collapse":
        res["report"].update(locked_edges=locked, live_edges=live, normal_crease_edges_in=at.get("normal_crease_edges_in"))
    (wd / "keep_uv_report.json").write_text(json.dumps(rep, indent=1))
    return res


def _outline_fallback(cli: str, geo: Path, target: int, plain: Path, report: dict) -> Path:
    """Spend less of the quadric cost on creases, but veto folds and compare at equal count."""
    alt = plain.with_name("outline.glb")
    rc, _, _, dt = _run([cli, "decimate", geo, "--target-faces", target, "--crease-weight", 0.05,
                         "--guard-folds", "-o", alt], 900)
    report.update(rc=rc, selected="plain", seconds=round(dt, 3))
    if rc or not alt.is_file():
        return plain
    keys = ("sil_iou_mean", "mean_vis", "back_facing_vis_share")
    for name, mesh in (("plain", plain), ("guarded", alt)):
        rc, so, se, dt = _run([cli, "bench-score", geo, mesh], 900)
        report["seconds"] = round(report["seconds"] + dt, 3)
        prefix = f"{name} bench-score"
        if rc:
            report["error"] = f"{prefix} exit {rc}: {_last_line(se)}".rstrip(": ")
            return plain
        try:
            row = json.loads(so)
        except ValueError:
            report["error"] = f"{prefix}: invalid JSON"
            return plain
        if not isinstance(row, dict):
            report["error"] = f"{prefix}: expected JSON object"
            return plain
        if row.get("status") != "ok":
            report["error"] = f"{prefix} status {row.get('status')!r}"
            return plain
        metrics = row.get("metrics")
        if not isinstance(metrics, dict):
            report["error"] = f"{prefix}: missing or invalid metrics"
            return plain
        if type(row.get("tris_out")) is not int:
            report["error"] = f"{prefix}: missing or invalid tris_out"
            return plain
        for key in keys:
            value = metrics.get(key)
            try:
                valid = type(value) in (float, int) and math.isfinite(value)
            except OverflowError:
                valid = False
            if not valid:
                report["error"] = f"{prefix}: missing or invalid {key}"
                return plain
        report[name] = {"faces": row["tris_out"], **{k: metrics[k] for k in keys}}
    a, b = report["plain"], report["guarded"]
    if (a["faces"] == b["faces"] == target and b["sil_iou_mean"] > a["sil_iou_mean"] + 0.001
            and b["mean_vis"] <= a["mean_vis"] and b["back_facing_vis_share"] <= a["back_facing_vis_share"]):
        report["selected"] = "guarded"
        return alt
    return plain


def run_bake(cli: str, inp: Path, target: int, wd: Path, tex: int, k: int, time_cap_s: float,
             inner_parts: str = "keep", source: str = "auto", geo: Path | None = None,
             outline_fallback: bool = False) -> dict:
    """`geo` (FYM-LOD351, --reduce-first): the mesh the geometry is made from; the bake still takes `inp`."""
    geo = geo or inp
    wd.mkdir(parents=True, exist_ok=True)
    py = sys.executable
    res: dict[str, Any] = {"ok": False}
    t0 = time.perf_counter()
    rc, so, se, dt = _run([py, REPO / "scripts/router/route.py", "--in", geo, "--budget", target, "--out",
                           wd / "route", "--k", k, "--fymesher", cli, "--time-cap-s", time_cap_s,
                           "--inner-parts", inner_parts] + (["--source", source] if source != "auto" else []),
                          int(time_cap_s * 3) + 300)
    res["route"] = {"rc": rc, "seconds": round(dt, 3), "summary": _try_json(so)}
    try:  # FYM-K1: what the router did with the inner parts
        rj = json.loads((wd / "route" / "route.json").read_text())
        ip = rj.get("inner_parts") or {}
        res["route"]["inner_parts"] = {"policy": ip.get("policy"), "outcome": ip.get("outcome")}
        if source == "auto" and (((ip.get("generated_shell") or {}).get("fired"))
                                 or (rj.get("consolidate") or {}).get("rule_fired")):
            res["route"]["looks_generated"] = True  # FYM-KL2: read by _make_lods for the advice (no extra call)
    except (OSError, ValueError):
        pass
    low = None
    if rc == 0:
        low = next(iter(sorted((wd / "route").glob("routed.*"))), None)
    if low is None:
        res["route"]["fallback"] = "builtin decimate (route.py exit %d)" % rc
        low = wd / "decimated.glb"
        rc2, so2, se2, dt2 = _run([cli, "decimate", geo, "--target-faces", target, "-o", low], 900)
        res["route"]["fallback_rc"] = rc2
        if rc2 not in CLI_WRITTEN or not low.is_file():
            res["error"] = f"geometry: route.py exit {rc}, fymesher decimate exit {rc2}: {_last_line(se2)}"
            res["seconds"] = round(time.perf_counter() - t0, 3)
            return res
        if outline_fallback and rc == 3 and rc2 == 0:
            res["route"]["outline"] = {}
            low = _outline_fallback(cli, geo, target, low, res["route"]["outline"])
    res["low"] = str(low)
    rc, so, se, dt = _run([py, REPO / "scripts/bake/bake.py", "--high", inp, "--low", low, "--out", wd / "bake",
                           "--size", tex, "--unwrap", "smart"], 7200)
    res["bake"] = {"rc": rc, "seconds": round(dt, 3)}
    res["seconds"] = round(time.perf_counter() - t0, 3)
    mesh = wd / "bake" / "low_baked.glb"
    if rc != 0 or not mesh.is_file():
        res["error"] = f"bake.py exit {rc}: {_last_line(se)}"
        return res
    try:
        rep = json.loads((wd / "bake" / "bake_report.json").read_text())
    except (OSError, ValueError):
        rep = {}
    faces = int(rep.get("low_faces") or 0)
    res.update(ok=True, mesh=str(mesh), faces=faces, missed_pct=missed_pct(faces, target),
               report={k: rep.get(k) for k in ("size", "unwrap", "uv_overlap_pct", "unbaked_features", "warnings",
                                               "seconds", "material")})
    res["report"]["ray_miss_pct"] = {k: v.get("ray_miss_pct") for k, v in (rep.get("maps") or {}).items()
                                     if isinstance(v, dict)}
    return res


def _try_json(s: str):
    try:
        return json.loads(s.strip().splitlines()[-1])
    except (ValueError, IndexError):
        return None


def cheap_score(cli: str, score_py: str, inp: Path, cand: dict) -> dict:
    out: dict[str, Any] = {}
    rc, so, se, _ = _run([score_py, HERE / "cheap_score.py", inp, cand["mesh"]], 900)
    if rc == 0 and _try_json(so):
        out.update(_try_json(so))
    else:
        out["tex_error"] = _last_line(se) or f"exit {rc}"
    rc, so, se, _ = _run([cli, "bench-score", inp, cand["mesh"]], 900)
    try:
        out["mean_vis"] = json.loads(so)["metrics"]["mean_vis"]
    except (ValueError, KeyError, TypeError):
        out["mean_vis_error"] = _last_line(se) or f"exit {rc}"
    return out


# ------------------------------------------------------------------ main flow
def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def _write_atomic(dest: Path, src: Path | None = None, text: str | None = None) -> None:
    tmp = dest.with_name(f".{dest.name}.{os.getpid()}.tmp")
    if tmp.is_symlink() or tmp.exists():
        tmp.unlink()
    _PENDING_TMPS.append(tmp)
    try:
        if src is not None:
            shutil.copyfile(src, tmp)
        else:
            tmp.write_text(text or "")
        os.replace(tmp, dest)
    finally:
        if tmp in _PENDING_TMPS:
            _PENDING_TMPS.remove(tmp)
        try:
            if tmp.is_symlink() or tmp.exists():
                tmp.unlink()
        except OSError:
            pass


def _progress_mod() -> Any:
    """FYM-P1: scripts/progress/reader.py, loaded once under a private module name."""
    import importlib.util
    name = "fymesher_progress_reader"
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, HERE.parent / "progress" / "reader.py")
        mod = importlib.util.module_from_spec(spec)  # type: ignore[arg-type]
        sys.modules[name] = mod
        spec.loader.exec_module(mod)  # type: ignore[union-attr]
    return sys.modules[name]


# FYM-P1: the run's progress stream (`--progress`), one stage per LOD (+ stage 0 convert on non-.glb); None = off
_PROGRESS: Any = None


def convert_input(cli: str, inp: Path, tmp: Path) -> tuple[Path, dict]:
    """FYM-IO1: a non-.glb input -> tmp/conv/input.glb through the CLI (attributes, materials and textures kept)."""
    rec = tmp / "convert_recipe.json"
    rec.write_text(json.dumps(CONVERT_RECIPE, indent=1))
    rc, so, se, dt = _run([cli, "run", rec, inp, "-o", tmp / "conv", "--attributes"], 900)
    out = tmp / "conv" / "input.glb"
    if rc != 0 or not out.is_file():
        raise Refused(f"input: fymesher cannot read {inp.name}: {_last_line(se) or f'exit {rc}'}")
    rep = _try_json(so) or {}
    return out, {"command": "fymesher run convert_recipe.json IN -o conv --attributes", "seconds": round(dt, 3),
                 "notes": rep.get("notes", [])}


def check_obj_libraries(src: Path) -> str | None:
    """FYM-FIX239: refuse an OBJ naming a library outside its directory, as bake.py does. Only the source OBJ shows it
    (the converted .glb names no library), and the loader reads `..\\x\\o.mtl` as a missing file and goes on.
    Returns why the check could not run (the loader then decides whether the file is readable)."""
    try:
        pr = model_probe.probe(src)
    except model_probe.ProbeError as e:
        return str(e)
    if pr.get("unchecked_references"):  # FYM-FIX262: as bake.py does
        raise Refused(f"input {src.name!r}: " + "; ".join(pr["unchecked_references"]))
    refused = pr.get("refused_libraries")
    if refused:
        names = ", ".join(repr(m) for m in refused)
        raise Refused(f"input {src.name!r}: mtllib {names} points outside the model's directory; "
                      "move the library and its textures next to the model")
    return None


def reduce_input(cli: str, src: Path, faces: int, out: Path, guard_folds: bool = False) -> dict | None:
    """FYM-LOD351: `src` -> `out` with about `faces` faces (geometry only). None + one stderr line when it fails."""
    flags = ["--guard-folds"] if guard_folds else []
    rc, _so, se, dt = _run([cli, "decimate", src, "--target-faces", faces, "--prepass", "auto", "-o", out, *flags], 3600)
    if rc not in CLI_WRITTEN or not out.is_file():
        print(f"make_lods: --reduce-first: fymesher decimate exit {rc}: {_last_line(se)}", file=sys.stderr, flush=True)
        return None
    return {"requested": faces, "faces": glb_tools.scene_triangles(out), "file": "work/reduced.glb",
            "command": f"fymesher decimate IN --target-faces {faces} --prepass auto -o work/reduced.glb" +
                       (" --guard-folds" if guard_folds else ""),
            "seconds": round(dt, 3)}


def surface_warning(candidate: dict) -> str | None:
    """Advisory only. Distances are in mesh units; the bake already reports percentages."""
    cage = candidate.get("cage") or {}
    diag, dist = cage.get("bbox_diag"), cage.get("dist_p99_low_to_high")
    miss = ((candidate.get("report") or {}).get("ray_miss_pct") or {}).get("basecolor")
    reasons = []
    if diag and dist is not None and dist > 0.03 * diag:
        reasons.append(f"surface p99 {100 * dist / diag:.2f}% of the input diagonal")
    if miss is not None and miss > 20:
        reasons.append(f"{miss:.2f}% missed base-colour rays")
    return "; ".join(reasons) + "; inspect this LOD or increase its face budget" if reasons else None


def check_surface(entry: dict, candidate: dict) -> None:
    warning = surface_warning(candidate)
    if warning:
        entry["surface_warning"] = warning
        print(f"make_lods: warning: {entry['name']}: {warning}", file=sys.stderr, flush=True)


def make_lods(a: argparse.Namespace) -> int:
    with __import__("tempfile").TemporaryDirectory(prefix="make_lods_") as tmp:
        return _make_lods(a, Path(tmp))


def _make_lods(a: argparse.Namespace, tmp: Path) -> int:
    if not a.fymesher or not Path(a.fymesher).is_file():
        raise Refused("set --fymesher or $FYMESHER_BIN to the fymesher CLI binary")
    if not 64 <= a.tex <= 8192:
        raise Refused(f"--tex {a.tex} outside 64..8192")
    if not 1 <= a.k <= 8:
        raise Refused(f"--k {a.k} outside 1..8")
    if not a.time_cap_s > 0:
        raise Refused("--time-cap-s must be > 0")
    preset = "--textured" if a.textured else "--relax-seams" if a.relax_seams else None
    if preset:
        if a.route not in (None, "keep-uv"):
            raise Refused(f"{preset} requires --route keep-uv or no explicit route")
        a.route = "keep-uv"
    a.route = resolve_route(a)  # FYM-KL2: --route unset -> the --source hint -> auto
    if a.outline_fallback and a.route not in ("auto", "bake", "best"):
        raise Refused("--outline-fallback requires --route auto, bake or best")
    if (a.guard_folds or a.close_reject_crossings) and (a.route != "aggressive" or a.solid):
        raise Refused("--guard-folds and --close-reject-crossings require --route aggressive without --solid")
    if a.functions is not None and a.route != "aggressive":
        raise Refused("--functions applies to --route aggressive only")
    tree = load_tree(a.tree) if a.route == "auto" else None
    if not a.inp.exists():
        raise Refused(f"input not found: {a.inp}")
    src, converted = a.inp.resolve(), None
    if src.suffix.lower() != ".glb":
        if not src.is_file():
            raise Refused(f"input is not a regular file: {a.inp}")
        if src.suffix.lower() not in INPUT_SUFFIXES:
            raise Refused(f"input must be a .glb, .gltf, .obj or .ply file (got {src.suffix or 'no extension'})")
        if _PROGRESS is not None:
            raw_spec = a.faces if a.faces is not None else a.lods
            est_lods = max(1, len([t for t in str(raw_spec or "").split(",") if t.strip()]))
            _PROGRESS.stage(f"convert {src.name} to .glb", 0, est_lods + 1)
        unchecked = check_obj_libraries(src) if src.suffix.lower() == ".obj" else None
        src, converted = convert_input(str(Path(a.fymesher).resolve()), src, tmp)
        if unchecked:
            print(f"make_lods: warning: material libraries not checked: {unchecked}", file=sys.stderr, flush=True)
    try:
        probe = model_probe.probe(src)
    except model_probe.ProbeError as e:
        raise Refused(f"input: {e}") from None
    try:
        faces_in = glb_tools.scene_triangles(src)  # node instances counted, like fymesher's loader
    except (glb_tools.GlbError, KeyError, IndexError, TypeError, ValueError) as e:
        raise Refused(f"input: cannot count its triangles ({type(e).__name__}: {str(e)[:120]})") from None
    if preset and not probe.get("has_uv"):
        raise Refused(f"{preset} requires texture coordinates (UV0 / TEXCOORD_0)")
    if faces_in < 8:
        raise Refused(f"input has {faces_in} triangles; nothing to reduce")
    lods = lod_targets(faces_in, a.lods, a.faces)
    ip_spec = resolve_inner_parts(a)
    lod_policies = parse_inner_parts(ip_spec, len(lods))
    if a.solid and (a.source != "generated" or a.route != "aggressive" or "keep" in lod_policies or a.functions):
        raise Refused("--solid requires --source generated, aggressive routing, inner parts drop and no --functions")
    # FYM-LOD351: decided before anything is written; None = the input is used as it is
    reduce_to = a.reduce_first if a.reduce_first != "off" and a.reduce_first < faces_in else None
    if reduce_to is not None and a.route in ("keep-uv", "best"):
        raise Refused(f"--reduce-first cannot keep the input's UVs: use --route auto, bake or aggressive, not {a.route}")
    if reduce_to is not None:
        if reduce_to <= lods[0]["target"]:
            raise Refused(f"--reduce-first {reduce_to} must be above the largest LOD budget ({lods[0]['target']} faces)")
        if not input_facts(probe)["bake_possible"]:
            raise Refused("--reduce-first bakes from the original: it needs UVs and a base-colour texture")
        if a.route == "auto":
            a.route, tree = "bake", None
    ri, ro = check_paths(a.inp, a.out, len(lods), a.sheet, a.force)
    if (a.reduce_first == "off" and faces_in > BIG_INPUT_FACES and a.route not in ("keep-uv", "best")
            and input_facts(probe)["bake_possible"] and lods[0]["target"] < 1_000_000):
        print(f"make_lods: {faces_in} input faces: --reduce-first 1000000 would be much faster (geometry on a reduced "
              "copy, textures still baked from the original)", file=sys.stderr, flush=True)
    cli = str(Path(a.fymesher).resolve())
    ro.mkdir(parents=True, exist_ok=True)
    work = ro / "work"
    if work.is_dir() and a.force:
        shutil.rmtree(work)
    work.mkdir()
    if converted is not None:
        shutil.copyfile(src, work / "input.glb")
        src = work / "input.glb"
        converted.update(file="work/input.glb", sha256=sha256(src))
    t_all = time.perf_counter()
    stage_off = 1 if converted is not None else 0
    geo_src, reduced = src, None  # geo_src: what the geometry steps read; src: the original, what the bake reads
    if reduce_to is not None:
        if _PROGRESS is not None:
            _PROGRESS.stage(f"reduce the input to {reduce_to} faces", stage_off,
                            len(lods) + stage_off + 1 + int(a.route == "aggressive"))
        reduced = reduce_input(cli, src, reduce_to, work / "reduced.glb", a.guard_folds)
        if reduced is None:
            return EXIT_FAIL
        geo_src = work / "reduced.glb"
        stage_off += 1
    base = input_facts(probe)
    doc: dict[str, Any] = {"schema": SCHEMA, "route_mode": a.route, "tree": str(a.tree) if tree else None,
                           "input": {"path": str(ri), "sha256": sha256(ri), "faces": faces_in,
                                     "texture_bytes": glb_tools.texture_bytes(src), "facts": base,
                                     "unbaked_features": probe.get("unbaked_features")},
                           "tex": a.tex, "k": a.k, "inner_parts": ip_spec,
                           "inner_parts_per_lod": {lod["name"]: pol for lod, pol in zip(lods, lod_policies)},
                           "lods": []}
    if reduced is not None:
        doc["reduce_first"] = reduced
    if a.route == "aggressive":
        if _PROGRESS is not None:
            # Diagnose, then clean, info and distance per skin. Don't map diagnose over the whole stage.
            _PROGRESS.stage("diagnose solid input" if a.solid else "diagnose and clean input", stage_off,
                            len(lods) + stage_off + 1, calls=1 if a.solid else 1 + 3 * len(set(lod_policies)))
        stage_off += 1
        doc["aggressive"] = aggressive.prepare(_run, cli, geo_src, work / "aggressive", [lod["target"] for lod in lods],
                                               lod_policies, solid=a.solid, guard_folds=a.guard_folds,
                                               close_reject_crossings=a.close_reject_crossings)
        if doc["aggressive"].get("ok") and a.source != "generated":
            # FYM-KL2 step 5: the authored-asset guard (--source generated overrides it)
            g = doc["aggressive"]["guard"] = aggressive.guard(_run, cli, geo_src, doc["aggressive"])
            if not g["ok"]:
                (work / "aggressive").mkdir(parents=True, exist_ok=True)
                (work / "aggressive" / "prepare.json").write_text(json.dumps(doc["aggressive"], indent=1))
                raise Refused(f"--route aggressive would drop visible parts ({g['why']}): this looks like an authored "
                              "multi-part asset; pass --source generated to force it")
    if a.source != "auto":
        doc["source"] = {"hint": a.source, "route": a.route, "inner_parts": ip_spec}
    if converted is not None:
        doc["input"]["converted"] = converted
    _write_atomic(ro / "LOD0.glb", src=src)
    doc["lods"].append({"name": "LOD0", "file": "LOD0.glb",
                        "route": "input (byte copy)" if converted is None else "input (converted to .glb by fymesher)",
                        "faces": faces_in, "target": faces_in, "reached": True,
                        "texture_bytes": doc["input"]["texture_bytes"], "sha256": sha256(src)})
    rc_all = EXIT_OK
    geo_kw = {} if reduced is None else {"geo": geo_src}
    if a.outline_fallback:
        geo_kw["outline_fallback"] = True
    stage_tot = len(lods) + stage_off
    for i_lod, lod in enumerate(lods):
        lod_ip = lod_policies[i_lod]
        if _PROGRESS is not None:
            _PROGRESS.stage(f"{lod['name']} ({i_lod + 1} of {len(lods)}): {lod['target']} faces",
                            i_lod + stage_off, stage_tot,
                            calls=2 if a.route in ("auto", "best") else 1)
        t0 = time.perf_counter()
        wd = work / lod["name"]
        keep = bake = None
        if a.route == "aggressive":
            entry = run_aggressive_lod(cli, src, doc["aggressive"], lod, wd / "aggressive", a.tex, ro, a.functions,
                                       lod_ip)
            entry["seconds"] = round(time.perf_counter() - t0, 3)
            if entry.get("file") is None:
                rc_all = EXIT_FAIL
            doc["lods"].append(entry)
            print(f"{lod['name']}: target {lod['target']} -> aggressive {entry.get('faces')} faces "
                  f"({(entry.get('candidates', {}).get('aggressive') or {}).get('geometry', {}).get('pick')}) "
                  f"{entry['seconds']:.1f}s", file=sys.stderr, flush=True)
            continue
        if a.route in ("auto", "keep-uv", "best"):
            keep = run_keep_uv(cli, src, lod["target"], wd / "keep_uv", a.textured, a.relax_seams)
        facts = lod_facts(base, lod, keep, a.tex)
        if a.route == "auto":
            decision = evaluate_rules(tree, facts)
        elif a.route == "best":
            decision = None
        else:
            decision = {"id": "forced", "pick": a.route, "why": f"--route {a.route}"}
        want_bake = a.route in ("bake", "best") or (decision and decision["pick"] == "bake")
        report = (keep or {}).get("report", {})
        if "locked_edges" in report:
            advice = "Raise the target"
            if base["bake_possible"]:
                advice = "Trying bake with new UVs" if want_bake else "Try --route bake with new UVs"
            if not a.relax_seams and probe.get("has_uv") and not want_bake:
                advice += " or use --relax-seams"
                if a.textured:
                    advice += " instead of --textured"
                advice += " (may lose small charts)"
            creases = report["normal_crease_edges_in"]
            detail = f"; input had {creases} normal-only creases" if creases else ""
            print(f"{lod['name']}: keep-uv stalled at {keep['faces']} faces: {report['locked_edges']}/"
                  f"{report['live_edges']} edges locked{detail}. {advice}.", file=sys.stderr, flush=True)
        if want_bake:
            if base["bake_possible"]:
                bake = run_bake(cli, src, lod["target"], wd / "bake", a.tex, a.k, a.time_cap_s, lod_ip,
                                **_source_kw(a), **geo_kw)
            else:
                bake = {"ok": False, "error": "bake.py would refuse: the input has no UVs or no base-colour texture"}
        if a.route == "auto" and decision["pick"] == "bake":
            facts = add_bake_facts(facts, bake)
            post = evaluate_rules(tree, facts, "after_bake") if keep and keep.get("ok") else None
            if post:
                decision = dict(post, first=decision)
        if a.route == "best":
            for c in (keep, bake):
                if c and c.get("ok"):
                    c["cheap"] = cheap_score(cli, a.score_python, src, c)
            decision = pick_best(keep, bake)
        pick = decision["pick"]
        chosen = {"keep-uv": keep, "bake": bake}.get(pick) if pick else None
        if not (chosen and chosen.get("ok")):
            other = "bake" if pick == "keep-uv" else "keep-uv"
            if other == "keep-uv" and keep is None and reduced is None:
                keep = run_keep_uv(cli, src, lod["target"], wd / "keep_uv")
            if other == "bake" and bake is None and base["bake_possible"] and not preset:
                bake = run_bake(cli, src, lod["target"], wd / "bake", a.tex, a.k, a.time_cap_s, lod_ip,
                                **_source_kw(a), **geo_kw)
            alt = {"keep-uv": keep, "bake": bake}[other]
            if alt and alt.get("ok"):
                decision = dict(decision, fallback_from=pick, why=decision["why"] + f"; FALLBACK: {pick} failed "
                                f"({(chosen or {}).get('error', 'not run')}), {other} used")
                pick, chosen = other, alt
            else:
                pick, chosen = None, None
        entry: dict[str, Any] = {"name": lod["name"], "target": lod["target"], "pct": lod["pct"],
                                 "ratio": lod["ratio"], "inner_parts": lod_ip, "facts": facts, "rule": decision,
                                 "candidates": {"keep-uv": keep, "bake": bake}}
        if chosen is None:
            entry.update(route=None, file=None, error="no candidate produced a mesh")
            rc_all = EXIT_FAIL
        else:
            dest = ro / f"{lod['name']}.glb"
            _write_atomic(dest, src=Path(chosen["mesh"]))
            entry.update(route=pick, file=dest.name, faces=chosen["faces"],
                         reached=chosen["missed_pct"] <= BUDGET_TOL_PCT, missed_pct=chosen["missed_pct"],
                         texture_bytes=glb_tools.texture_bytes(dest), sha256=sha256(dest))
            if pick == "bake":
                check_surface(entry, chosen)
        entry["seconds"] = round(time.perf_counter() - t0, 3)
        doc["lods"].append(entry)
        print(f"{lod['name']}: target {lod['target']} -> {entry.get('route')} {entry.get('faces')} faces "
              f"({decision['id'] if decision else '-'}) {entry['seconds']:.1f}s", file=sys.stderr, flush=True)
    looks_gen = [((e.get("candidates") or {}).get("bake") or {}).get("route", {}).pop("looks_generated", False)
                 for e in doc["lods"][1:] if ((e.get("candidates") or {}).get("bake") or {}).get("route")]
    if a.source == "auto" and any(looks_gen):  # lods.json unchanged under auto: the flag is popped above
        print(f"make_lods: {SOURCE_ADVICE}", file=sys.stderr, flush=True)
    if a.sheet:
        doc["sheet"] = render_sheet(ro, [e for e in doc["lods"] if e.get("file")])
    doc["seconds_total"] = round(time.perf_counter() - t_all, 3)
    missed = [e["name"] for e in doc["lods"] if e.get("file") and e.get("reached") is False]
    doc["all_reached"] = not missed
    if missed and rc_all == EXIT_OK and getattr(a, "allow_over_budget", False):
        print(f"make_lods: warning: budget missed by more than {BUDGET_TOL_PCT:g} % on {', '.join(missed)} "
              "(accepted: --allow-over-budget)", file=sys.stderr, flush=True)
    elif missed and rc_all == EXIT_OK:
        rc_all = EXIT_MISSED  # FYM-KL1 / FYM-BH1: never exit 0 with a missed budget
        print(f"make_lods: budget missed by more than {BUDGET_TOL_PCT:g} % on {', '.join(missed)} (exit {EXIT_MISSED}; "
              "pass --allow-over-budget to accept it)", file=sys.stderr, flush=True)
    _write_atomic(ro / "lods.json", text=json.dumps(doc, indent=1))
    print(json.dumps({"out": str(ro), "lods": [{k: e.get(k) for k in ("name", "route", "faces", "target", "reached")}
                                              for e in doc["lods"]], "seconds": doc["seconds_total"]}))
    return rc_all


def run_aggressive_lod(cli: str, src: Path, prep: dict, lod: dict, wd: Path, tex: int, ro: Path,
                       functions_py: str | None = None, inner_parts: str = "drop") -> dict:
    """FYM-KL1: one LOD of --route aggressive (aggressive.py); same lods.json entry shape as the other routes."""
    entry: dict[str, Any] = {"name": lod["name"], "target": lod["target"], "pct": lod["pct"], "ratio": lod["ratio"],
                             "inner_parts": inner_parts,
                             "rule": {"id": "forced", "pick": "aggressive", "why": "--route aggressive"}}
    if not prep.get("ok"):
        cand = {"ok": False, "error": prep.get("error", "aggressive preparation failed")}
    else:
        geo = aggressive.geometry(_run, cli, prep, lod["target"], wd, inner_parts)
        if not geo.get("ok"):
            cand = {"ok": False, "geometry": geo, "error": geo.get("error")}
        else:
            if functions_py and not geo.get("missed"):
                fn = aggressive.functions_candidate(_run, cli, functions_py, src,
                                               aggressive.skin_for(prep, inner_parts), geo, lod["target"], wd)
                geo["functions"] = fn
                if fn.get("kept") and fn.get("mesh"):
                    geo = dict(geo, pick="functions", mesh=fn["mesh"], faces=fn["faces"],
                               missed_pct=aggressive.missed_pct(fn["faces"], lod["target"]))
            cand = aggressive.finish(_run, cli, sys.executable, REPO / "scripts/bake/bake.py", src, prep, geo,
                                     lod["target"], wd, tex)
    entry["candidates"] = {"aggressive": cand}
    if not cand.get("ok"):
        entry.update(route=None, file=None, error=cand.get("error") or "no mesh")
        return entry
    dest = ro / f"{lod['name']}.glb"
    _write_atomic(dest, src=Path(cand["mesh"]))
    entry.update(route="aggressive", file=dest.name, faces=cand["faces"], reached=cand["missed_pct"] <= BUDGET_TOL_PCT,
                 missed_pct=cand["missed_pct"], watertight=cand.get("watertight"), components=cand.get("components"),
                 texture_bytes=glb_tools.texture_bytes(dest), sha256=sha256(dest))
    check_surface(entry, cand)
    return entry


def render_sheet(ro: Path, entries: list[dict]) -> dict:
    job = {"items": [{"name": e["name"], "path": str(ro / e["file"]),
                      "label": f"{e['name']} {e.get('route', '')} {e.get('faces')} f"} for e in entries],
           "out": str(ro / "sheet.png"), "res": 384}
    jp = ro / "work" / "sheet_job.json"
    jp.write_text(json.dumps(job, indent=1))
    blender = os.environ.get("BLENDER_BIN", "blender")
    cmd = [blender, "-b", "--factory-startup", "-P", str(HERE / "_blender_sheet.py"), "--", str(jp)]
    if shutil.which("orch-res"):
        cmd = ["orch-res", "run", "blender", "--"] + ["timeout", "-s", "KILL", "900"] + cmd
    rc, so, se, dt = _run(cmd, 1200)
    ok = rc == 0 and (ro / "sheet.png").is_file()
    return {"file": "sheet.png" if ok else None, "rc": rc, "seconds": round(dt, 2),
            **({} if ok else {"error": _last_line(se) or _last_line(so)})}


def _normalize_path_argv(argv: list[str], parser: argparse.ArgumentParser) -> list[str]:
    """Allow path values with a leading dash (`--in -foo.ply`) when passed as two argv tokens."""
    known_opts = set(parser._option_string_actions.keys())
    path_opts = {"--in", "--out", "--fymesher", "--tree"}
    out: list[str] = []
    i = 0
    while i < len(argv):
        tok = argv[i]
        if tok == "--":
            out.extend(argv[i:])
            break
        if tok in path_opts and i + 1 < len(argv):
            nxt = argv[i + 1]
            if nxt.startswith("-") and nxt.split("=", 1)[0] not in known_opts:
                out.append(f"{tok}={nxt}")
                i += 2
                continue
        out.append(tok)
        i += 1
    return out


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    raw_argv = sys.argv[1:] if argv is None else list(argv)
    a = parser.parse_args(_normalize_path_argv(raw_argv, parser))
    fym_process.ensure_sigchld_default()
    prev_term = signal.getsignal(signal.SIGTERM)
    prev_int = signal.getsignal(signal.SIGINT)

    global _PROGRESS, _HOLD_SIGNALS, _HELD_SIGNAL
    _HOLD_SIGNALS, _HELD_SIGNAL = False, None

    def _on_signal(signum: int, _frame) -> None:
        global _HELD_SIGNAL
        if _HOLD_SIGNALS:
            _HELD_SIGNAL = signum
            return
        raise _Terminated(signum)

    signal.signal(signal.SIGTERM, _on_signal)
    signal.signal(signal.SIGINT, _on_signal)
    prev_hup = signal.getsignal(signal.SIGHUP) if hasattr(signal, "SIGHUP") else signal.SIG_IGN
    if prev_hup != signal.SIG_IGN:  # ignored by the parent (nohup): stays ignored
        signal.signal(signal.SIGHUP, _on_signal)
    fw = _progress_mod().Forwarder("make_lods.py", a.progress)
    fw.__enter__()
    _PROGRESS = fw if fw.enabled else None
    try:
        rc = make_lods(a)
        fw.finish(rc, None if rc == EXIT_OK else f"exit {rc}")
        return rc
    except Refused as e:
        print(f"make_lods: {e}", file=sys.stderr)
        fw.finish(EXIT_REFUSED, str(e))
        return EXIT_REFUSED
    except _Terminated as e:
        _kill_proc_tree(_ACTIVE_PROC)
        print(f"make_lods: terminated by signal {e.signum}", file=sys.stderr)
        fw.finish(128 + e.signum, "cancelled")
        return 128 + e.signum
    finally:
        fw.__exit__(None, None, None)
        _PROGRESS = None
        _kill_proc_tree(_ACTIVE_PROC)
        for p in list(_PENDING_TMPS):
            try:
                if p.is_symlink() or p.exists():
                    p.unlink()
            except OSError:
                pass
        _PENDING_TMPS.clear()
        _HELD_SIGNAL = None
        signal.signal(signal.SIGTERM, prev_term)
        signal.signal(signal.SIGINT, prev_int)
        if prev_hup != signal.SIG_IGN:
            signal.signal(signal.SIGHUP, prev_hup)


if __name__ == "__main__":
    sys.exit(main())
