#!/usr/bin/env python3
"""Scripted texture bake: carry a textured source model's maps onto a reduced mesh, headless, with Blender.

    python3 scripts/bake/bake.py --high <textured .glb/.gltf/.obj> --low <reduced mesh .glb/.obj with UVs> \
        --out <dir> [--size 2048] [--maps basecolor,normal,ao,metalrough,emission] [--orm] [--force-textures] \
        [--strict] [--cage auto|<float>] [--margin-px 8] [--samples 16] [--unwrap none|smart] \
        [--double-sided auto|on|off] [--miss-fallback none|nearest]

This file never imports bpy. It validates the arguments and probes both models in plain python (refusals happen
before Blender starts and before anything is written), then runs `_blender_bake.py` in Blender headless
(through `orch-res run blender` when that command exists, else bare `blender`) and writes
`bake_report.json` (schema fymesher.bake/1). Paths are handed to Blender in a JSON job file, never put into
python source. See scripts/bake/README.md.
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
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
if str(Path(__file__).resolve().parents[1]) not in sys.path:
    sys.path.append(str(Path(__file__).resolve().parents[1]))
import bake_mem  # noqa: E402
import fym_process  # noqa: E402
import model_probe  # noqa: E402

SCHEMA = "fymesher.bake/1"
HERE = Path(__file__).resolve().parent
BLENDER_SCRIPT = HERE / "_blender_bake.py"
ALL_MAPS = ("basecolor", "normal", "ao", "metalrough", "emission")
DEFAULT_MAPS = ",".join(ALL_MAPS)
MODEL_EXT = (".glb", ".gltf", ".obj")
MIN_SIZE = 16
MAX_SIZE = 16384
UV_EPS = 1e-6
TIMEOUT_S = 900  # floor; see timeout_for()
SEED = 0


class Refusal(Exception):
    """A clean refusal: one line, exit code 2, nothing written."""


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="bake.py", description=__doc__.split("\n\n")[0])
    ap.add_argument("--high", required=True, help="textured source model (.glb/.gltf/.obj)")
    ap.add_argument("--low", required=True, help="reduced mesh WITH UVs (.glb/.gltf/.obj)")
    ap.add_argument("--out", required=True, help="output directory (created)")
    ap.add_argument("--size", type=int, default=2048,
                    help=f"texture size in px, square ({MIN_SIZE}..{MAX_SIZE}, default 2048)")
    ap.add_argument("--tile-px", type=int, default=bake_mem.DEFAULT_TILE, dest="tile_px",
                    help=f"Cycles bake tile edge in px ({bake_mem.MIN_TILE}..{bake_mem.MAX_TILE}, default "
                         f"{bake_mem.DEFAULT_TILE}): the peak memory of a bake is set by this, not by --size")
    ap.add_argument("--maps", default=DEFAULT_MAPS,
                    help=f"comma list of {','.join(ALL_MAPS)} (default: all). metalrough = glTF metallicRoughness "
                         "(G = roughness, B = metallic, linear); emission = emissive colour (sRGB). A channel that is "
                         "one constant over the whole bake is written as a glTF factor, not as a texture")
    ap.add_argument("--orm", action="store_true",
                    help="pack AO into the R channel of the metallicRoughness texture (orm.png) and point the glTF "
                         "occlusionTexture at that same image (needs ao and metalrough in --maps)")
    ap.add_argument("--force-textures", action="store_true", dest="force_textures",
                    help="write metalrough / emission as textures even when they are one constant (default: factors)")
    ap.add_argument("--strict", action="store_true",
                    help="exit 2 (before Blender starts) when the high model uses a material feature the bake cannot "
                         "carry (transmission, clearcoat, sheen, specular, unlit, vertex colours, ...); "
                         "default: warn and report them in bake_report.json unbaked_features")
    ap.add_argument("--cage", default="auto", help="auto (2%% of the high bbox diagonal) or a distance in model units")
    ap.add_argument("--margin-px", type=int, default=8, help="gutter in px (default 8)")
    ap.add_argument("--samples", type=int, default=16, help="Cycles samples (default 16)")
    ap.add_argument("--unwrap", choices=("none", "smart"), default="none",
                    help="smart: Smart UV Project the low mesh when (and only when) it has no UVs; "
                         "to replace existing or tiled UVs outside [0, 1], run `fymesher uv` on the low mesh first")
    ap.add_argument("--double-sided", choices=("auto", "on", "off"), default="auto", dest="double_sided",
                    help="baked material doubleSided: auto (default: false only when all high materials are "
                         "single-sided), on (always double-sided, old behaviour), off (always single-sided)")
    ap.add_argument("--miss-fallback", choices=("none", "nearest"), default="none", dest="miss_fallback",
                    help="FYM-KL2: texels whose cage ray misses the high model get, in the colour maps (basecolor + "
                         "alpha, metalrough, emission), the value at the NEAREST high point (a copy of the low, "
                         "subdivided and snapped onto the high, baked with a short cage); counted per map as "
                         "fallback_pct next to ray_miss_pct, which stays the share of texels no cage ray reached. "
                         "normal / ao misses keep the neutral fill. Default none (as before)")
    return ap


def parse_cage(text: str):
    if text == "auto":
        return "auto"
    try:
        v = float(text)
    except ValueError:
        raise Refusal(f"--cage must be 'auto' or a positive number, got {text!r}")
    if not (v > 0.0) or v != v or v == float("inf"):
        raise Refusal(f"--cage must be 'auto' or a positive finite number, got {text!r}")
    return v


def map_file(name: str, orm: bool = False) -> str:
    """Output PNG name of a map."""
    if name == "metalrough":
        return "orm.png" if orm else "metallicRoughness.png"
    return f"{name}.png"


def out_files(out: Path, maps: list[str], orm: bool = False) -> list[Path]:
    return [out / map_file(m, orm) for m in maps] + [out / "low_baked.glb", out / "bake_report.json"]


def earlier_outputs(out: Path) -> set[Path]:
    """Files an earlier bake wrote into `out`: listed in its bake_report.json and unchanged since (sha256). Empty when
    the report cannot be trusted, so nothing is released from protection."""
    names = {map_file(m, orm) for m in ALL_MAPS for orm in (False, True)} | {"low_baked.glb"}
    report = out / "bake_report.json"
    found: set[Path] = set()
    try:
        if report.is_symlink() or not report.is_file():
            return found
        doc = json.loads(report.read_text(encoding="utf-8"))
        if doc["schema"] != SCHEMA:
            return found
        for entry in (*doc["maps"].values(), doc["outputs"]["low_baked_glb"]):
            name = entry.get("file")
            if name not in names:
                continue
            f = out / name
            if not f.is_symlink() and f.is_file() and sha256_file(f) == entry.get("sha256"):
                found.add(f.resolve())
    except (OSError, ValueError, KeyError, TypeError, AttributeError, RecursionError):
        return set()
    return found


def feature_warning(unbaked: dict) -> str:
    parts = [f"{m}: {', '.join(f)}" for m, f in unbaked.items()]
    return "high model uses material features the bake cannot carry (" + "; ".join(parts) + ")"


def validate(args: argparse.Namespace) -> dict:
    """All refusals. Returns the validated job description; raises Refusal. Writes nothing."""
    if not (MIN_SIZE <= args.size <= MAX_SIZE):
        raise Refusal(f"--size must be {MIN_SIZE}..{MAX_SIZE}, got {args.size}")
    if not (0 <= args.margin_px <= args.size // 4):
        raise Refusal(f"--margin-px must be 0..size/4 ({args.size // 4}), got {args.margin_px}")
    if not (1 <= args.samples <= 4096):
        raise Refusal(f"--samples must be 1..4096, got {args.samples}")
    if not (bake_mem.MIN_TILE <= args.tile_px <= bake_mem.MAX_TILE):
        raise Refusal(f"--tile-px must be {bake_mem.MIN_TILE}..{bake_mem.MAX_TILE}, got {args.tile_px}")
    maps = [m.strip() for m in args.maps.split(",") if m.strip()]
    if not maps:
        raise Refusal("--maps is empty")
    bad = [m for m in maps if m not in ALL_MAPS]
    if bad:
        raise Refusal(f"unknown map {bad[0]!r} in --maps (valid: {','.join(ALL_MAPS)})")
    if len(set(maps)) != len(maps):
        raise Refusal("--maps lists a map twice")
    cage = parse_cage(args.cage)
    double_sided = getattr(args, "double_sided", "auto")
    if double_sided not in ("auto", "on", "off"):
        raise Refusal(f"--double-sided must be 'auto', 'on' or 'off', got {double_sided!r}")
    orm = bool(getattr(args, "orm", False))
    if orm and not {"ao", "metalrough"} <= set(maps):
        raise Refusal("--orm needs both ao and metalrough in --maps")

    high, low, out = Path(args.high), Path(args.low), Path(args.out)
    for label, p in (("--high", high), ("--low", low)):
        if not p.is_file():
            raise Refusal(f"{label} {str(p)!r} is not a regular file")
        if p.suffix.lower() not in MODEL_EXT:
            raise Refusal(f"{label} {p.name!r}: unsupported extension (use .glb, .gltf or .obj)")
    if out.is_symlink():
        raise Refusal(f"--out {str(out)!r} is a symlink")
    if out.exists() and not out.is_dir():
        raise Refusal(f"--out {str(out)!r} exists and is not a directory")
    if high.resolve() == low.resolve() or os.path.samefile(high, low):
        raise Refusal("--high and --low are the same file")

    def _check_output_targets(protected: set[Path], origins: dict[str, str] | None = None) -> None:
        # Check same-file (symlinks via resolve(), hard links via samefile()), symlinks (no write-through), and dirs.
        for f in out_files(out, maps, orm):
            try:
                fres = f.resolve()
            except (RuntimeError, OSError):
                fres = None
            same = fres is not None and fres in protected
            hit = fres if same else None
            if not same and not f.is_symlink() and f.exists():
                for inp in protected:
                    if inp.exists() and os.path.samefile(f, inp):
                        same, hit = True, inp
                        break
            if same:
                origin = (origins or {}).get(str(hit))
                raise Refusal(f"output path {str(f)!r} is the same file as an input"
                              + (f" (named by {origin})" if origin else ""))
            if f.is_symlink():
                raise Refusal(f"output path {str(f)!r} is a symlink")
            if f.is_dir():
                raise Refusal(f"output path {str(f)!r} is a directory")
            if f.exists() and not f.is_file():
                raise Refusal(f"output path {str(f)!r} is not a regular file")

    _check_output_targets({high.resolve(), low.resolve()})

    try:
        hp = model_probe.probe(high)
        lp = model_probe.probe(low)
    except model_probe.ProbeError as e:
        raise Refusal(str(e))
    for side, path, pr in (("high", high, hp), ("low", low, lp)):
        if pr.get("unchecked_references"):
            # FYM-UX1g: references the probe did not enumerate may name files an output would replace; refuse
            raise Refusal(f"{side} model {path.name!r}: " + "; ".join(pr["unchecked_references"])
                          + "; shorten the line so its references can be checked against the outputs")
        if pr.get("refused_libraries"):
            # FYM-FIX222: its textures were not read, so an output could replace one of them
            names = ", ".join(repr(m) for m in pr["refused_libraries"])
            raise Refusal(f"{side} model {path.name!r}: mtllib {names} points outside the model's directory; "
                          "move the library and its textures next to the model")
    high_refs = {Path(p) for p in hp.get("referenced_files", [])}
    low_refs = {Path(p) for p in lp.get("referenced_files", [])}
    # Re-bake: the bake ignores the low's materials, so a low-side reference to an unchanged earlier output of this
    # --out may be replaced. The model files and everything the high references stay protected.
    protected_all = {high.resolve(), low.resolve()} | high_refs | (low_refs - earlier_outputs(out))
    _check_output_targets(protected_all,
                          {**lp.get("reference_origins", {}), **hp.get("reference_origins", {})})
    if not hp["base_color_texture"]:
        why = " (the texture file it names is missing)" if hp.get("base_color_texture_missing_file") else ""
        raise Refusal(f"high model {high.name!r} has no base-colour texture{why}; "
                      "vertex / flat colour baking is not implemented")
    unwrap_applied = False
    if not lp["has_uv"]:
        if args.unwrap == "smart":
            unwrap_applied = True
        else:
            raise Refusal(f"low mesh {low.name!r} has no UVs; give it UVs or pass --unwrap smart")
    else:
        lo, hi = lp["uv_min"], lp["uv_max"]
        if (lo is None or hi is None or not all(math.isfinite(x) for x in (*lo, *hi))
                or min(lo) < -UV_EPS or max(hi) > 1.0 + UV_EPS):
            bounds = (f" (u {lo[0]:.4g}..{hi[0]:.4g}, v {lo[1]:.4g}..{hi[1]:.4g})"
                      if lo is not None and hi is not None else "")
            raise Refusal(
                f"low mesh {low.name!r} has UVs outside [0, 1]{bounds}; run `fymesher uv` on the low mesh first "
                "(or repack them into [0, 1]; --unwrap smart only runs when the low mesh has no UVs)"
            )
    unbaked = hp.get("unbaked_features") or {}
    if unbaked and getattr(args, "strict", False):
        raise Refusal(feature_warning(unbaked) + " and --strict is set")
    alpha = hp.get("alpha") or {}
    if alpha and "basecolor" in maps:
        modes = {a["mode"] for a in alpha.values()}
        mode = "BLEND" if "BLEND" in modes else "MASK"
        cutoffs = sorted({a["cutoff"] for a in alpha.values() if a.get("cutoff") is not None})
        job_alpha = {"mode": mode, "cutoff": cutoffs[0] if (mode == "MASK" and cutoffs) else None,
                     "materials": sorted(alpha)}
    else:
        job_alpha = None
    carried = dict(hp.get("carried_features") or {})
    if job_alpha:
        carried["alpha"] = job_alpha
    faces = hp.get("faces") or 0
    return {"high_faces_est": int(faces), "high": high, "low": low, "out": out, "maps": maps, "cage": cage,
            "unwrap_applied": unwrap_applied, "high_probe": hp, "low_probe": lp, "orm": orm,
            "unbaked_features": unbaked, "carried_features": carried, "alpha": job_alpha,
            "double_sided": double_sided}


def timeout_for(size: int, samples: int, n_maps: int) -> int:  # n_maps = bake passes (alpha counts as one)
    """Kill timeout for the Blender run: the 900 s floor, plus a per-texel allowance that grows with the bake work
    (maps + the hit-mask pass) x samples, so a legitimate 8192 px bake is not killed by the small-size timeout."""
    return int(max(TIMEOUT_S, 60.0 + (n_maps + 1) * samples * size * size * 1.0e-6))


def blender_command(job_file: Path, use_lease: bool | None = None, timeout_s: int = TIMEOUT_S) -> list[str]:
    blender = os.environ.get("BLENDER_BIN", "blender")
    inner = ["timeout", "-s", "KILL", str(timeout_s), blender, "-b", "--factory-startup",
             "-P", str(BLENDER_SCRIPT), "--", str(job_file)]
    if use_lease is None:
        use_lease = shutil.which("orch-res") is not None
    return (["orch-res", "run", "blender", "--"] + inner) if use_lease else inner


class _Terminated(BaseException):
    def __init__(self, signum: int):
        super().__init__(signum)
        self.signum = signum


def _descendant_pids(root_pid: int) -> list[int]:
    """Return `root_pid` and all its live descendant PIDs by reading `/proc/*/stat` (Linux, stdlib only)."""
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
            fields = stat_txt[rparen + 2 :].split()
            ppid = int(fields[1])
            children.setdefault(ppid, []).append(pid)
        except (OSError, ValueError, IndexError):
            continue
    out: list[int] = []
    stack = [root_pid]
    seen: set[int] = set()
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
            fields = stat[stat.rindex(b")") + 1 :].split()  # the name before ")" may hold spaces and ")"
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


def _kill_proc_group(proc: subprocess.Popen | None) -> bool:
    """Terminate `proc` and its entire descendant tree (incl. separate process groups created by `timeout`), also if
    `proc` itself has already exited. False = not proven clean."""
    if proc is None:
        return True
    clean = fym_process.terminate(proc, _descendant_pids, _pid_alive)
    if not clean:
        print("bake.py: warning: could not confirm that every child process has ended", file=sys.stderr)
    return clean


def run(args: argparse.Namespace, argv: list[str] | None = None) -> int:
    try:
        v = validate(args)
    except Refusal as e:
        print(f"bake.py: refused: {e}", file=sys.stderr)
        return 2
    if v["unbaked_features"]:
        print(f"bake.py: warning: {feature_warning(v['unbaked_features'])}; see unbaked_features in bake_report.json",
              file=sys.stderr)
    out: Path = v["out"]
    if shutil.which(os.environ.get("BLENDER_BIN", "blender")) is None:
        print("bake.py: blender is not installed (set BLENDER_BIN or put blender on PATH)", file=sys.stderr)
        return 1
    msg = bake_mem.heavy_message(args.size, v["high_faces_est"], args.tile_px)
    if msg:
        print(msg, file=sys.stderr)
    stage = Path(tempfile.mkdtemp(prefix="fymesher_bake_", dir=os.environ.get("TMPDIR") or None))
    proc: subprocess.Popen | None = None
    pending_tmps: list[Path] = []
    created_out_dir = False
    committing = False
    holding = False  # True while the child is being started or stopped
    deferred_sig: int | None = None

    def _on_signal(signum: int, _frame) -> None:
        nonlocal deferred_sig
        if committing or holding:
            deferred_sig = signum
            return
        raise _Terminated(signum)

    prev_term = signal.getsignal(signal.SIGTERM)
    prev_int = signal.getsignal(signal.SIGINT)
    signal.signal(signal.SIGTERM, _on_signal)
    signal.signal(signal.SIGINT, _on_signal)
    prev_hup = signal.getsignal(signal.SIGHUP) if hasattr(signal, "SIGHUP") else signal.SIG_IGN
    if prev_hup != signal.SIG_IGN:  # ignored by the parent (nohup): stays ignored
        signal.signal(signal.SIGHUP, _on_signal)
    try:
        job = {
            "high": str(v["high"].resolve()), "low": str(v["low"].resolve()),
            "high_ext": v["high"].suffix.lower(), "low_ext": v["low"].suffix.lower(),
            "stage": str(stage),
            "size": args.size, "tile": args.tile_px, "maps": v["maps"], "cage": v["cage"], "margin_px": args.margin_px,
            "samples": args.samples, "unwrap_smart": v["unwrap_applied"], "seed": SEED,
            "orm": v["orm"], "force_textures": bool(getattr(args, "force_textures", False)), "alpha": v["alpha"],
            "double_sided": v["double_sided"],
            **({"miss_fallback": args.miss_fallback} if getattr(args, "miss_fallback", "none") != "none" else {}),
            "result": str(stage / "blender_result.json"),
        }
        if os.environ.get("FYMESHER_BAKE_TRACE"):  # opt-in per-stage RSS trace (appended, one line per stage)
            job["trace"] = os.path.abspath(os.environ["FYMESHER_BAKE_TRACE"])
        job_file = stage / "job.json"
        job_file.write_text(json.dumps(job, indent=1))
        n_pass = len(v["maps"]) + (1 if v["alpha"] else 0)
        cmd = blender_command(job_file, timeout_s=timeout_for(args.size, args.samples, n_pass))
        child_env = os.environ.copy()
        child_env["TMPDIR"] = str(stage)  # keep Blender's own temp dir inside `stage` so cleanup leaves nothing behind
        t0 = time.monotonic()
        holding = True  # a cancel inside Popen would lose the handle of a child that already runs
        try:
            proc = fym_process.spawn(
                cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                text=True, env=child_env,
            )
        finally:
            holding = False
            if deferred_sig is not None:
                raise _Terminated(deferred_sig)
        stdout_s, stderr_s = proc.communicate()
        secs = time.monotonic() - t0
        res_path = stage / "blender_result.json"
        if proc.returncode != 0 or not res_path.is_file():
            tail = " | ".join((stdout_s + stderr_s).strip().splitlines()[-3:])
            print(f"bake.py: Blender failed (exit {proc.returncode}): {tail[:400]}", file=sys.stderr)
            return 1
        bres = json.loads(res_path.read_text())
        if bres.get("error"):
            print(f"bake.py: bake failed: {bres['error']}", file=sys.stderr)
            return 1

        # Re-check output symlinks right before commit (closes TOCTOU) and prepare outputs into hidden temp
        # files inside `out` before atomic os.replace so SIGTERM never leaves partial output files.
        if out.is_symlink():
            print(f"bake.py: refused: --out {str(out)!r} is a symlink", file=sys.stderr)
            return 2
        for f in out_files(out, v["maps"], v["orm"]):
            if f.is_symlink():
                print(f"bake.py: refused: output path {str(f)!r} is a symlink", file=sys.stderr)
                return 2

        per_map = {}
        staged_pairs: list[tuple[Path, Path]] = []
        written: list[str] = []
        for m in v["maps"]:
            info = dict(bres["maps"][m])
            png = info.get("png")
            if png is None:  # a constant channel written as a glTF factor: no PNG
                per_map[m] = dict(info, file=None, sha256=None)
                continue
            src = stage / png
            per_map[m] = dict(info, file=png, sha256=sha256_file(src))
            staged_pairs.append((src, out / png))
            written.append(png)
        glb_src = stage / "low_baked.glb"
        try:  # second reader (no Blender): every slot of the exported material must resolve to an embedded image
            glb_slots = model_probe.glb_material_slots(glb_src)
        except model_probe.ProbeError as e:
            print(f"bake.py: bake failed: the exported GLB does not read back: {e}", file=sys.stderr)
            return 1
        staged_pairs.append((glb_src, out / "low_baked.glb"))
        report = {
            "schema": SCHEMA,
            "inputs": {k: {"path": str(v[k]), "sha256": sha256_file(v[k]), "bytes": v[k].stat().st_size}
                       for k in ("high", "low")},
            "size": args.size, "tile_px": min(args.tile_px, args.size), "margin_px": args.margin_px, "samples": args.samples, "seed": SEED,
            "engine": "CYCLES CPU, denoise off, adaptive sampling off",
            "cage": bres["cage"],
            **({"miss_fallback": bres["miss_fallback"]} if bres.get("miss_fallback") else {}),
            "unwrap": {"requested": args.unwrap, "applied": bool(v["unwrap_applied"])},
            "uv_overlap_texels": int(bres.get("uv_overlap_texels", 0)),
            "uv_overlap_pct": float(bres.get("uv_overlap_pct", 0.0)),
            "maps": per_map,
            "outputs": {"low_baked_glb": {"file": "low_baked.glb", "sha256": sha256_file(glb_src),
                                          "materials": glb_slots}},
            "low_faces": bres.get("low_faces"), "high_faces": bres.get("high_faces"),
            "material": bres.get("material", {}),
            "unbaked_features": v["unbaked_features"],
            "carried_features": v["carried_features"],
            "warnings": ([feature_warning(v["unbaked_features"])] if v["unbaked_features"] else [])
            + bres.get("warnings", []),
            "seconds": round(secs, 2),
            "blender_version": bres.get("blender_version"),
            "command": cmd,
            "job": job,
            "argv": [sys.executable, str(Path(__file__).resolve()), *(sys.argv[1:] if argv is None else argv)],
        }
        rp_stage = stage / "bake_report.json"
        rp_stage.write_text(json.dumps(report, indent=2) + "\n")
        staged_pairs.append((rp_stage, out / "bake_report.json"))

        if not out.exists():
            out.mkdir(parents=True, exist_ok=True)
            created_out_dir = True
        umask = os.umask(0)
        os.umask(umask)
        replace_pairs: list[tuple[Path, Path]] = []
        for src, dst in staged_pairs:
            # FYM-FIX211: an unpredictable, exclusively created temp name. A predictable one could be planted as a
            # symlink in --out, and the cross-device copy below would then write through it into any user file.
            fd, tmp_name = tempfile.mkstemp(prefix=".bake_tmp_", suffix=f"_{dst.name}", dir=out)
            tmp_dst = Path(tmp_name)
            pending_tmps.append(tmp_dst)
            with os.fdopen(fd, "wb") as tmp_f:
                try:
                    os.replace(src, tmp_dst)
                except OSError:  # other filesystem: copy through the descriptor, never by name
                    with open(src, "rb") as src_f:
                        shutil.copyfileobj(src_f, tmp_f)
                    os.fchmod(tmp_f.fileno(), 0o666 & ~umask)
            replace_pairs.append((tmp_dst, dst))
        committing = True
        for tmp_dst, dst in replace_pairs:
            os.replace(tmp_dst, dst)
        pending_tmps.clear()
        committing = False
        if deferred_sig is not None:
            return 128 + deferred_sig
        print(f"bake.py: wrote {', '.join(sorted(written + ['low_baked.glb', 'bake_report.json']))} to {out} "
              f"in {secs:.1f}s")
        return 0
    except _Terminated as e:
        holding = True  # a second signal must not cut the cleanup short
        _kill_proc_group(proc)
        print(f"bake.py: terminated by signal {e.signum}", file=sys.stderr)
        return 128 + e.signum
    finally:
        if proc is not None and proc.returncode is None:  # not after a normal exit
            _kill_proc_group(proc)
        for p in pending_tmps:
            try:
                p.unlink(missing_ok=True)
            except OSError:
                pass
        if created_out_dir and pending_tmps:
            try:
                out.rmdir()
            except OSError:
                pass
        shutil.rmtree(stage, ignore_errors=True)
        signal.signal(signal.SIGTERM, prev_term)
        signal.signal(signal.SIGINT, prev_int)
        if prev_hup != signal.SIG_IGN:
            signal.signal(signal.SIGHUP, prev_hup)


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    fym_process.ensure_sigchld_default()
    return run(args, argv)


if __name__ == "__main__":
    sys.exit(main())
