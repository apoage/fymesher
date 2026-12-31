#!/usr/bin/env python3
"""FYM-FS1 function search: ONE command from a mesh to the found program, its emitted mesh and the cooked residual.

    python3 scripts/structure/run.py --in model.glb|obj --out DIR --budget N [--min] [--fymesher BIN]

1. load + exact-weld the input; per-face visibility from `fymesher visibility` (fix 2 / 4);
2. cull whole components no camera sees (fix 4); search the functions behind the shape (symmetry, repetition,
   revolution, analytic parts, planar slabs, the S1 / S1b inverse-CSG program search) with the fidelity, draft and
   program-fit gates (fix 1);
3. emit every found term with its known-optimal topology at the budget (terms that do not pay their triangles go back to
   the residual: fix 3) and cook the rest with `fymesher voxel` / `fymesher decimate`;
4. write DIR/structure.obj and DIR/program.json (schema fymesher.structure_program/1: the found terms, their fit errors,
   the explained visible-exterior share, per-term triangles, what was cooked as residual and with which recipe).

`--probe` runs steps 1-2 only and writes program.json with `decision` (the router's cheap pre-filter reads it); the
analysis is cached in DIR/analysis.json so a following full run on the same input reuses it.

Exit codes: 0 ok, 2 bad input / arguments, 3 the run produced no mesh, 10 declined (--decline-exit: the search found
nothing worth emitting; or, with or without --decline-exit, FYM-FS12's output guard found the emitted mesh is not the
input's shape: program.json `guard`, the mesh kept as guard_rejected_<level>.obj), 124 timeout.
Deterministic: no clocks or absolute paths in program.json; two runs give byte-identical files (tested).
Needs numpy, scipy, manifold3d (scripts/spikes/requirements.txt pins the versions); without manifold3d it exits 2
with a one-line message.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import signal
import sys
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
SCHEMA = "fymesher.structure_program/1"
EXIT_OK, EXIT_BAD, EXIT_NO_MESH, EXIT_TIMEOUT = 0, 2, 3, 124
EXIT_DECLINED = 10  # no mesh written: --decline-exit and the search found nothing worth emitting (router pre-filter), or
                    # (terms engine, FYM-FS1b) a level cannot meet its budget / would open a closed input
MESH_EXTS = (".obj", ".glb", ".gltf")
DECLINE_SHARE = 0.05  # the spike's 5 % line: below it the search found nothing worth emitting (router pre-filter)
FIXES_DEFAULT = ("visible", "cull", "pay", "fit")
_DROP_KEYS = frozenset(("seconds", "times", "wall", "welded_obj", "input", "output", "path", "mesh", "face_vis", "fids"))
_DROP_SUFFIXES = ("_seconds", "_times", "_s")


class _DeadlineExceeded(BaseException):
    """--timeout expired (SIGALRM). Not an Exception: the `except Exception` / `except OSError` fallbacks of optional steps
    (the CSG hint and the code it calls) must not swallow it, the alarm is one-shot."""


def _need_deps(engine: str = "spike") -> str | None:
    missing = []
    need = (("numpy", "numpy"), ("scipy", "scipy")) + ((("manifold3d", "manifold3d"),) if engine == "spike" else ())
    for mod, pkg in need:
        try:
            __import__(mod)
        except ImportError:
            missing.append(pkg)
    if missing:
        return (f"structure: missing Python package(s) {', '.join(missing)}: install scripts/spikes/requirements.txt "
                f"into a venv and run this script with that venv's python")
    return None


def _clean(o: Any, ndigits: int = 6) -> Any:
    """Deterministic JSON view: drop timings / absolute paths / per-face arrays, round floats."""
    if isinstance(o, dict):
        out = {}
        for k, v in o.items():
            ks = str(k)
            if ks in _DROP_KEYS or ks.endswith(_DROP_SUFFIXES):
                continue
            out[ks] = _clean(v, ndigits)
        return out
    if isinstance(o, (list, tuple)):
        return [_clean(v, ndigits) for v in o]
    if isinstance(o, float):
        return round(o, ndigits)
    if hasattr(o, "item") and not isinstance(o, (str, bytes)):  # numpy scalar
        return _clean(o.item(), ndigits)
    return o


def _dump(doc: dict[str, Any]) -> str:
    keep = ("input", "mesh")  # top-level names (file names, not paths) survive the cleaning
    return json.dumps({k: (v if k in keep else _clean(v)) for k, v in doc.items()}, indent=1, sort_keys=True) + "\n"


def _sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _terms_view(analysis: dict[str, Any]) -> list[dict[str, Any]]:
    """The found terms with their fit errors (single-part program search or per-part analytic fits)."""
    terms: list[dict[str, Any]] = []
    for t in analysis.get("accepted_terms") or []:
        fid = t.get("fidelity") or {}
        terms.append({"op": t.get("op", "add"), "type": (t.get("spec") or {}).get("type"), "source": t.get("src"),
                      "fit_p50_h": fid.get("p50_vox"), "fit_p90_h": fid.get("p90_vox"), "draft_h": fid.get("draft_vox"),
                      "exposed_frac": fid.get("exposed_frac"), "spec": t.get("spec")})
    for t in (analysis.get("analytic_terms") or []) + (analysis.get("slab_terms") or []):
        terms.append({"op": "add", "type": t.get("kind"), "source": f"component:{t.get('comp')}",
                      "instance_of": t.get("proto_comp") if t.get("proto_comp") not in (None, t.get("comp")) else None,
                      "area": t.get("area"), "spec": t.get("spec")})
    return terms


def write_mesh_copy(src_obj: Path, dest: Path) -> None:
    """Copy an OBJ (v / f lines) to dest: .obj verbatim, .glb as a minimal glTF 2.0 binary (positions + indices)."""
    import struct
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.suffix.lower() == ".obj":
        shutil.copyfile(src_obj, dest)
        return
    import numpy as np
    vs, fs = [], []
    for ln in src_obj.read_text().splitlines():
        if ln.startswith("v "):
            vs.append([float(x) for x in ln.split()[1:4]])
        elif ln.startswith("f "):
            idx = [int(x.split("/")[0]) - 1 for x in ln.split()[1:]]
            fs += [[idx[0], idx[k], idx[k + 1]] for k in range(1, len(idx) - 1)]
    V = np.asarray(vs, np.float32).reshape(-1, 3)
    F = np.asarray(fs, np.uint32).reshape(-1, 3)
    vb, ib = V.tobytes(), F.tobytes()
    pad = lambda b, c=b"\x00": b + c * ((4 - len(b) % 4) % 4)  # noqa: E731
    vb = pad(vb)
    gltf = {"asset": {"version": "2.0", "generator": "fymesher structure run.py"}, "scene": 0,
            "scenes": [{"nodes": [0]}], "nodes": [{"mesh": 0}],
            "meshes": [{"primitives": [{"attributes": {"POSITION": 0}, "indices": 1, "mode": 4}]}],
            "buffers": [{"byteLength": len(vb) + len(ib)}],
            "bufferViews": [{"buffer": 0, "byteOffset": 0, "byteLength": len(V) * 12, "target": 34962},
                            {"buffer": 0, "byteOffset": len(vb), "byteLength": len(ib), "target": 34963}],
            "accessors": [{"bufferView": 0, "componentType": 5126, "count": int(len(V)), "type": "VEC3",
                           "min": V.min(0).tolist() if len(V) else [0, 0, 0],
                           "max": V.max(0).tolist() if len(V) else [0, 0, 0]},
                          {"bufferView": 1, "componentType": 5125, "count": int(F.size), "type": "SCALAR"}]}
    js = pad(json.dumps(gltf, separators=(",", ":")).encode(), b" ")
    bin_ = pad(vb + ib)
    total = 12 + 8 + len(js) + 8 + len(bin_)
    with open(dest, "wb") as f:
        f.write(struct.pack("<III", 0x46546C67, 2, total))
        f.write(struct.pack("<II", len(js), 0x4E4F534A) + js)
        f.write(struct.pack("<II", len(bin_), 0x004E4942) + bin_)


def decision_of(analysis: dict[str, Any]) -> dict[str, Any]:
    share = analysis.get("explained_visible_share")
    if share is None:
        share = analysis.get("explained_surface_share", 0.0)
    has_rep = bool((analysis.get("repetition") or {}).get("groups"))
    n_terms = len(_terms_view(analysis))
    found = (n_terms > 0 and float(share) >= DECLINE_SHARE)
    why = (f"explained visible share {float(share):.4f} >= {DECLINE_SHARE} with {n_terms} term(s)" if found else
           f"explained visible share {float(share):.4f} < {DECLINE_SHARE} or no term found: the arm declines "
           f"(the residual cook alone would be a plain voxel / decimate arm)")
    if (analysis.get("fit_gate") or {}).get("declined"):
        why += "; program fit gate declined the found program (input near it disagrees)"
    return {"found": found, "explained_visible_share": round(float(share), 4), "terms": n_terms,
            "repetition_groups": len((analysis.get("repetition") or {}).get("groups") or []) if has_rep else 0,
            "line": DECLINE_SHARE, "why": why}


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


# FYM-P1: the run's progress stream (`--progress`); None = off
_PROGRESS: Any = None


def _pstage(name: str, i: int, n: int) -> None:
    if _PROGRESS is not None:
        _PROGRESS.stage(name, i, n)


def main(argv: list[str] | None = None) -> int:
    if signal.getsignal(signal.SIGCHLD) == signal.SIG_IGN:  # inherited over exec: a failed CLI call would report exit 0
        signal.signal(signal.SIGCHLD, signal.SIG_DFL)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--in", dest="inp", required=True, type=Path, help="input mesh (.obj, .glb, .gltf)")
    ap.add_argument("--out", required=True, type=Path, help="output directory (created)")
    ap.add_argument("--budget", type=int, help="target triangles (> 0)")
    ap.add_argument("--min", action="store_true", help="as few triangles as the found program needs")
    ap.add_argument("--probe", action="store_true", help="search only: write program.json with the decision, no mesh")
    ap.add_argument("--fymesher", default=os.environ.get("FYMESHER_BIN", ""), help="CLI binary (default $FYMESHER_BIN)")
    ap.add_argument("--timeout", type=int, default=900, help="wall-clock seconds")
    ap.add_argument("--fixes", default=",".join(FIXES_DEFAULT),
                    help="FYM-FS1 fixes to apply (comma list of visible,cull,pay,fit; 'none' = the FYM-S2 spike rules)")
    ap.add_argument("--engine", choices=("spike", "terms"), default=None,
                    help="spike = the S2 pipeline (default for --budget / --min); terms = the term-interface search "
                         "(scripts/structure/terms; default and required for --levels)")
    ap.add_argument("--levels", default=None,
                    help="comma list of budgets and/or 'min': emit the whole ladder from ONE found program "
                         "(DIR/level_<b>.obj + DIR/guides_<b>.json per level)")
    ap.add_argument("--split", choices=("none", "parts"), default="none",
                    help="terms engine (FYM-FS6, opt-in): 'parts' splits a FUSED scene into part seeds, scores terms "
                         "with the CSG-aware loss, cooks the unexplained rest + soup crumbs by fymesher voxel and joins "
                         "everything into ONE watertight object (exact union; needs manifold3d, else a stated voxel "
                         "fallback); 'none' (default) = the FS1b engine unchanged")
    ap.add_argument("--families", default="",
                    help="terms engine (FYM-FS11): comma list of '+name' opt-in term families that join the search, "
                         "e.g. '+brep_patches' (analytic patches bounded by feature curves: a whole-shape term that "
                         "competes with the greedy program by description length at every level); default: none")
    ap.add_argument("--regions", choices=("whole", "partial"), default="whole",
                    help="terms engine (FYM-FS13, opt-in): 'partial' = a component that is not explained as a whole "
                         "also gets primitive regions INSIDE it (plane / cylinder / cone / sphere, RANSAC-style "
                         "proposals); accepted ruled regions are redrawn from their own boundary on the cooked mesh "
                         "(watertight stitch, the rest stays decimated); 'whole' (default) = a component is explained "
                         "whole or cooked")
    ap.add_argument("--no-csg-hint", action="store_true",
                    help="terms engine: do not offer the spike's inverse-CSG program as a candidate")
    ap.add_argument("--decline-exit", action="store_true",
                    help=f"exit {EXIT_DECLINED} with no mesh when the search finds nothing (explained visible share "
                         f"< {DECLINE_SHARE}): the router arm's pre-filter, no residual cooking spent")
    ap.add_argument("--guard-min-silhouette", action="store_true",
                    help="FYM-FS12 output guard: also apply the silhouette line (mean view IoU >= 0.5) at the 'min' "
                         "level (default: measured, not judged there: 'min' drops every detail by definition)")
    ap.add_argument("--copy-to", type=Path, default=None,
                    help="also write the (first level's) mesh here (.obj or .glb), e.g. a bench candidate path")
    ap.add_argument("--keep-work", action="store_true", help="keep DIR/work (scratch)")
    ap.add_argument("--progress", default=None, metavar="stderr|fd:N|PATH",
                    help="FYM-P1: progress events (JSON lines, docs/API.md, FYM-P1 additions): load / analyse / emit (spike) or "
                         "load / terms, the CLI calls' events forwarded as the stage fraction")
    try:
        a = ap.parse_args(argv)
    except SystemExit as e:
        return EXIT_BAD if e.code else EXIT_OK
    global _PROGRESS
    pmod = _progress_mod()
    fw = pmod.Forwarder("structure/run.py", a.progress)
    _PROGRESS = fw if fw.enabled else None
    try:
        with fw, pmod.CancelScope():
            rc = _main_parsed(a)
            fw.finish(rc, None if rc in (EXIT_OK, EXIT_DECLINED, EXIT_NO_MESH) else f"exit {rc}")
    except KeyboardInterrupt:
        print("structure: cancelled", file=sys.stderr)
        rc = pmod.EXIT_CANCELLED
    finally:
        _PROGRESS = None
    return rc


def _main_parsed(a: argparse.Namespace) -> int:

    def bad(msg: str) -> int:
        print(f"structure: {msg}", file=sys.stderr)
        return EXIT_BAD

    inp = a.inp.expanduser()
    if not inp.is_file():
        return bad(f"input is not a file: {a.inp}")
    if inp.suffix.lower() not in MESH_EXTS:
        return bad(f"input must be one of {', '.join(MESH_EXTS)}: {a.inp}")
    engine = a.engine or ("terms" if a.levels else "spike")
    if a.levels and engine != "terms":
        return bad("--levels needs --engine terms")
    if a.regions != "whole" and (engine != "terms" or a.split != "none"):
        return bad("--regions partial needs --engine terms (or --levels) without --split")
    levels = None
    if a.levels:
        if a.min or a.budget is not None:
            return bad("give --levels OR --budget / --min, not both")
        sys.path.insert(0, str(HERE))
        from terms_engine import parse_levels  # noqa: E402
        try:
            levels = parse_levels(a.levels)
        except ValueError as e:
            return bad(f"--levels: {e}")
    elif not a.probe:
        if a.min == (a.budget is not None):
            return bad("give exactly one of --budget N, --min or --levels")
        if a.budget is not None and a.budget <= 0:
            return bad("--budget must be > 0")
    out = a.out.expanduser().resolve()
    if out.is_file():
        return bad(f"--out is a file: {a.out}")
    if inp.resolve().is_relative_to(out):
        return bad("the input lies inside --out")
    fixes = tuple(x for x in a.fixes.split(",") if x and x != "none")
    if any(x not in FIXES_DEFAULT for x in fixes):
        return bad(f"--fixes: unknown name in {a.fixes!r} (known: {','.join(FIXES_DEFAULT)} or none)")
    if a.timeout <= 0:
        return bad("--timeout must be > 0")
    if a.copy_to is not None and a.copy_to.suffix.lower() not in (".obj", ".glb"):
        return bad(f"--copy-to must end in .obj or .glb: {a.copy_to}")
    dep = _need_deps(engine)
    if dep:
        print(dep, file=sys.stderr)
        return EXIT_BAD
    cli = Path(a.fymesher) if a.fymesher else None
    if cli is None or not cli.is_file():
        return bad("set --fymesher or $FYMESHER_BIN to the fymesher CLI binary")
    cli = cli.absolute()  # a bare name given to subprocess is looked up on PATH, not in the current directory

    sys.path.insert(0, str(HERE))
    from fym_io import load_any_mesh  # noqa: E402
    if engine == "spike":
        import structure_arm as SA  # noqa: E402

    n_st = 2 if engine == "terms" else 3
    _pstage("load", 0, n_st)
    try:
        V0, F0 = load_any_mesh(inp, weld=True)
    except Exception as e:  # unreadable / malformed mesh
        return bad(f"cannot read mesh {a.inp}: {type(e).__name__}: {str(e)[:200]}")
    if len(F0) == 0:
        return bad(f"mesh has no faces: {a.inp}")

    def _alarm(signum, frame):
        raise _DeadlineExceeded(f"structure run exceeded --timeout {a.timeout}s")

    signal.signal(signal.SIGALRM, _alarm)
    if a.split != "none" and engine != "terms":
        return bad("--split needs --engine terms (or --levels)")
    opt_in: tuple[str, ...] = ()
    if a.families:
        if engine != "terms" or a.split != "none":
            return bad("--families needs --engine terms (or --levels) without --split")
        names = [x.strip() for x in a.families.split(",") if x.strip()]
        if any(not x.startswith("+") or len(x) < 2 for x in names):
            return bad(f"--families: give '+name' items (comma list), got {a.families!r}")
        import terms as _T  # noqa: E402
        known = _T.families()
        unknown = [x[1:] for x in names if x[1:] not in known]
        if unknown:
            return bad(f"--families: unknown family {', '.join(unknown)} (known: {', '.join(sorted(known))})")
        opt_in = tuple(sorted({x[1:] for x in names}))
    a.opt_in = opt_in
    if engine == "terms":
        _pstage("terms", 1, n_st)
        signal.alarm(a.timeout)
        try:
            if a.split == "parts":
                return _run_scene(a, inp, out, cli, fixes, levels, V0, F0)
            return _run_terms(a, inp, out, cli, fixes, levels, V0, F0)
        except (_DeadlineExceeded, TimeoutError) as e:
            print(f"structure: {e}", file=sys.stderr)
            return EXIT_TIMEOUT
        finally:
            signal.alarm(0)
            if not a.keep_work and (out / "work").exists():
                shutil.rmtree(out / "work", ignore_errors=True)
    work = out / "work"
    cache = out / "analysis.json"
    setup_done = False  # a failed setup must not delete a preexisting out/work
    try:
        signal.alarm(a.timeout)
        out.mkdir(parents=True, exist_ok=True)
        in_hash = _sha256(inp)
        setup_done = True
        analysis = None
        if cache.is_file():
            try:
                c = json.loads(cache.read_text())
                if c.get("input_sha256") == in_hash and c.get("fixes") == sorted(fixes) and Path(c["welded_obj"]).is_file() \
                        and c.get("face_comp") is not None:  # FYM-FS12: older caches lack the per-face labels
                    analysis = c
            except (ValueError, KeyError):
                analysis = None
        if analysis is None:
            if work.exists():
                shutil.rmtree(work)
            work.mkdir(parents=True)
            _pstage("analyse", 1, n_st)
            analysis = SA.analyse_structure(inp, work, fixes=fixes, cli=cli)
            analysis["input_sha256"] = in_hash
            welded = out / "analysis.welded.obj"
            shutil.copy2(analysis["welded_obj"], welded)
            analysis["welded_obj"] = str(welded)
            cache.write_text(json.dumps(analysis))
        dec = decision_of(analysis)
        doc: dict[str, Any] = {
            "schema": SCHEMA,
            "input": inp.name,
            "input_sha256": in_hash,
            "input_faces_welded": int(len(F0)),
            "budget": "min" if a.min else a.budget,
            "fixes": sorted(fixes),
            "decision": dec,
            "pipeline": analysis.get("pipeline"),
            "culled_hidden": analysis.get("culled_hidden"),
            "fit_gate": analysis.get("fit_gate"),
            "explained_surface_share_raw": analysis.get("explained_surface_share"),
            "explained_visible_share": analysis.get("explained_visible_share"),
            "symmetry_planes": (analysis.get("symmetry") or {}).get("planes", []),
            "repetition": {k: v for k, v in (analysis.get("repetition") or {}).items() if k != "groups"},
            "terms": _terms_view(analysis),
        }
        if a.probe or (a.decline_exit and not dec["found"]):
            if not a.probe:
                doc["status"] = "declined"
            (out / "program.json").write_text(_dump(doc))
            print(json.dumps({"status": "probe" if a.probe else "declined", **dec}))
            return EXIT_OK if a.probe else EXIT_DECLINED
        work.mkdir(parents=True, exist_ok=True)
        mesh_out = out / "structure.obj"
        _pstage("emit", 2, n_st)
        emit = SA.emit_from_analysis(analysis, "min" if a.min else int(a.budget), mesh_out, work, cli,
                                     timeout_s=max(30, a.timeout - 30), fixes=fixes)
        doc["emit"] = {
            "mode": emit.get("mode"),
            "output_tris": emit.get("output_tris"),
            "program_tris": emit.get("program_tris", emit.get("output_tris") if emit.get("mode") == "program_only" else 0),
            "residual_tris": emit.get("residual_tris", emit.get("output_tris") if emit.get("mode") == "all_residual_fallback" else 0),
            "residual_recipe": (f"fymesher {emit['fallback_used']}" if emit.get("fallback_used") else None),
            "explained_share_used": emit.get("explained_surface_share"),
            "program_terms_emitted": emit.get("program_terms"),
            "symmetry_applied": emit.get("symmetry_applied"),
            "pay_rule": emit.get("pay_rule"),
            "per_term": (emit.get("emit_info") or {}).get("allocs") or (emit.get("emit_info") or {}).get("terms"),
            "watertight": emit.get("watertight"),
        }
        ok = bool(emit.get("ok")) and mesh_out.is_file()
        if ok:  # FYM-FS12 output guard: a wrong shape is declined, never returned as ok
            lvl = "min" if a.min else str(int(a.budget))
            doc["guard"], bad = _guard_levels(cli, inp, out, [(lvl, "structure.obj")], V0, F0, a.timeout,
                                         a.guard_min_silhouette)
            if bad is not None:
                doc["status"] = "declined"
                doc["mesh"] = None
                doc["decision"] = {**dec, "why": _guard_why(bad)}
                (out / "program.json").write_text(_dump(doc))
                print(json.dumps({"status": "declined", "why": doc["decision"]["why"]}))
                return EXIT_DECLINED
        doc["status"] = "ok" if ok else "no_mesh"
        doc["mesh"] = "structure.obj" if ok else None
        (out / "program.json").write_text(_dump(doc))
        if ok and a.copy_to is not None:
            write_mesh_copy(mesh_out, a.copy_to)
        print(json.dumps({"status": doc["status"], "mode": emit.get("mode"), "tris": emit.get("output_tris"),
                          "explained_visible_share": dec["explained_visible_share"]}))
        return EXIT_OK if ok else EXIT_NO_MESH
    except (_DeadlineExceeded, TimeoutError) as e:
        if not setup_done and not isinstance(e, _DeadlineExceeded):
            raise  # ordinary OS ETIMEDOUT during setup propagates
        print(f"structure: {e}", file=sys.stderr)
        return EXIT_TIMEOUT
    finally:
        signal.alarm(0)
        if setup_done and not a.keep_work and work.exists():
            shutil.rmtree(work, ignore_errors=True)


def _compare_plain(cli, inp, out, work, lv, program, V, F, vis, timeout_s):
    """Use the actual emitted count, not the requested ceiling. Never substitute an unguarded mesh."""
    import fym_io
    import output_guard as OG
    import terms_engine as TE

    n = lv["tris"]
    plain = work / "plain.obj"
    plain.unlink(missing_ok=True)
    note = lv["comparison"] = {"selected": "program", "faces": n, "program": program.get("quality")}
    try:
        args = ["decimate", str(inp), "-o", str(plain), "--target-faces", str(n)]
        rc, _, err = fym_io._run_fymesher(cli, args, timeout_s)
        welded = work / "input_welded.glb"
        if rc == 2 and welded.is_file():
            plain.unlink(missing_ok=True)
            args[1] = str(welded)
            rc, _, err = fym_io._run_fymesher(cli, args, timeout_s)
        if rc not in fym_io.CLI_WRITTEN or not plain.is_file():
            raise ValueError(f"exit {rc}, no usable output: {err.strip()[-120:]}".rstrip(": "))
        vp, fp = fym_io.load_any_mesh(plain, weld=False)
        if not len(fp):
            raise ValueError("empty output")
    except (ValueError, OSError, IndexError) as e:
        note["why"] = f"plain decimate target {n}: {e}"
        lv.setdefault("cook_failures", []).append(note["why"])
        return program
    if len(fp) != n:
        note["why"] = f"plain decimate returned {len(fp)} faces, not {n}"
        return program
    be = TE.boundary_edge_count(vp, fp)
    if be and lv["watertight"]["input_closed"]:
        note["why"] = "plain would open the closed input"
        return program
    check = OG.check(cli, inp, plain, V, F, vis, timeout_s=timeout_s, ref_fallback=welded)
    note["plain"] = check.get("quality")
    take, note["why"] = OG.prefer_plain(program, check)
    if not take:
        return program

    # --keep-work preserves the rejected drawing for inspection alongside the cook scratch.
    (out / lv["obj"]).replace(out / "work" / f"program_{lv['level']}.obj")
    plain.replace(out / lv["obj"])
    note["selected"] = "plain"
    # Keep the history of partial redraw attempts, not their face indices on the discarded mesh.
    residual = {"faces_in": len(F), "recipe": f"fymesher decimate --target-faces {n}", "budget": n, "tris": n}
    if "partial" in lv["residual"]:
        residual["partial"] = {"cooks": lv["residual"]["partial"]["cooks"], "selected": False}
    lv.update(program_tris=0, residual_tris=n, residual=residual, per_region=[], dropped_detail=[],
              resolution_used=lv["resolution"], term_detail_coarsened_steps=0, components_moved_to_residual=0)
    lv["watertight"]["output_boundary_edges"] = be
    guides = out / lv["guides"]
    g = json.loads(guides.read_text())
    g.update(strokes=[], loops=[])
    g["meta"]["note"] = "plain reduction: no program guides"
    guides.write_text(json.dumps(g, indent=1, sort_keys=True) + "\n")
    return check


def _guard_levels(cli: Path, inp: Path, out: Path, objs: list[tuple[str, str]], V0, F0, timeout_s: int,
                  min_silhouette: bool = False, terms_levels=None) -> tuple[list[dict[str, Any]], dict[str, Any] | None]:
    """FYM-FS12 output guard (output_guard.py) on every emitted mesh [(level, file name in out)]: returns the per-level
    verdicts and the first failing one (None = all pass). A failing mesh is kept as guard_rejected_<level>.obj for
    inspection; the run then DECLINES (exit 10): a wrong shape is never returned as `ok`."""
    import fym_io
    import output_guard as OG
    rows, bad = [], None
    gw = out / "guard_work"
    gw.mkdir(parents=True, exist_ok=True)
    try:  # per-face visibility of the welded input (the missing-parts measure is visible-area weighted)
        welded = gw / "input_welded.glb"
        fym_io.write_glb_vf(welded, V0, F0)
        vis = fym_io.visibility_scores(cli, welded, len(F0), gw, timeout_s=min(600, max(30, timeout_s)))
        for level, name in objs:
            r = OG.check(cli, inp, out / name, V0, F0, vis, timeout_s=min(600, max(30, timeout_s)),
                         sil_applies=(level != "min" or min_silhouette), ref_fallback=welded)
            if terms_levels and level != "min":
                lv = terms_levels[level]
                start, end = lv["residual"].get("partial", {}).get("redrawn_face_range", (0, 0))
                if lv["program_tris"] or end > start:
                    r = _compare_plain(cli, inp, out, gw, lv, r, V0, F0, vis, min(600, max(30, timeout_s)))
            row = {"level": level, "pass": r["pass"], "why": r["why"], "measured": r["measured"],
                   "thresholds": r["thresholds"], "reference": r["reference"].split(" (")[0]}
            rows.append(row)
            if not r["pass"] and bad is None:
                bad = row
    finally:
        shutil.rmtree(gw, ignore_errors=True)
    if bad is not None:
        for level, name in objs:
            if (out / name).is_file():
                (out / name).replace(out / f"guard_rejected_{level}.obj")
    return rows, bad


def _guard_why(bad: dict[str, Any]) -> str:
    return f"output guard, level {bad['level']}: " + "; ".join(bad["why"]) + ": the emitted mesh is not the input's shape"


CSG_HINT_MAX_FACES = 250_000  # legacy spike half-edge CSG hint is skipped on dense (> 250k face) meshes


def _run_terms(a, inp: Path, out: Path, cli: Path, fixes: tuple[str, ...], levels, V0, F0) -> int:
    """Terms engine: one program, the whole ladder (scripts/structure/terms_engine.py)."""
    import numpy as np
    import fym_io
    import terms as T
    import terms_engine as TE
    out.mkdir(parents=True, exist_ok=True)
    work = out / "work"
    work.mkdir(parents=True, exist_ok=True)
    vis = None
    if "visible" in fixes or "cull" in fixes:
        welded = work / "input_welded.glb"
        fym_io.write_glb_vf(welded, V0, F0)
        vis = fym_io.visibility_scores(cli, welded, len(F0), work, timeout_s=max(10, a.timeout - 10))
    hints = None
    if not a.no_csg_hint and len(F0) <= CSG_HINT_MAX_FACES:
        try:
            import importlib
            importlib.import_module("manifold3d")
            import structure_arm as SA
            if fym_io.mesh_components(V0, F0)[0] == 1:
                an_s = SA.analyse_structure(inp, work / "spike", fixes=tuple(x for x in fixes if x != "fit"), cli=cli)
                prog = [{"op": t.get("op", "add"), "spec": t["spec"]} for t in an_s.get("accepted_terms") or []]
                hints = [prog] if prog else None
        except Exception:
            hints = None
    partial = getattr(a, "regions", "whole") == "partial"
    an = TE.analyse(np.asarray(V0, float), np.asarray(F0, np.int64), vis, hints, fixes, opt_in=a.opt_in,
                    **({"regions_mode": "partial"} if partial else {}))
    share = TE.explained_visible_share(an)
    n_acc = sum(1 for r in an["regions"] if r.get("searched") and r["program"].accepted)
    if partial:  # FYM-FS13: accepted drawable regions inside components count too
        share += TE.partial_explained_share(an)
        n_acc += sum(1 for p in TE.partial_props(an) if p["accepted"] and p["emittable"])
    found = n_acc > 0 and share >= DECLINE_SHARE
    dec = {"found": found, "explained_visible_share": round(share, 4), "accepted_regions": n_acc, "line": DECLINE_SHARE,
           "why": (f"explained visible share {share:.4f} >= {DECLINE_SHARE} over {n_acc} accepted region(s)" if found
                   else f"explained visible share {share:.4f} < {DECLINE_SHARE} or no region accepted: the arm declines")}
    doc: dict[str, Any] = {
        "schema": "fymesher.structure_program/2", "engine": "terms", "input": inp.name, "input_sha256": _sha256(inp),
        "input_faces_welded": int(len(F0)), "fixes": sorted(fixes), "decision": dec,
        "families": sorted(T.families()), **({"families_opt_in": list(a.opt_in)} if a.opt_in else {}), "loss": {"definition": "terms.common_loss: dist_in + dist_out + "
                                                   f"{T.W_SIL} x (1 - silhouette IoU) + {T.W_NRM} x normal deviation, "
                                                   "in units of h", "accept_h": T.ACCEPT_LOSS, "price_per_param": T.PRICE},
        "culled_hidden": an["culled_hidden"], "h": an["h"],
        "regions": [{"component": r["component"], "visible_share": r["visible_share"], "searched": r["searched"],
                     "accepted": bool(r.get("searched") and r["program"].accepted)} for r in an["regions"]],
        "terms": TE.program_view(an),
    }
    if partial:
        doc["regions_mode"] = "partial"
        doc["regions_partial"] = _partial_view(an)
    if a.probe or (a.decline_exit and not found):
        if not a.probe:
            doc["status"] = "declined"
        (out / "program.json").write_text(_dump(doc))
        print(json.dumps({"status": "probe" if a.probe else "declined", **dec}))
        return EXIT_OK if a.probe else EXIT_DECLINED
    if levels is None:
        levels = [None if a.min else int(a.budget)]
    doc["levels"] = []
    for b in levels:
        doc["levels"].append(TE.emit_level(an, b, out, TE.level_name(b), cli, max(30, a.timeout - 30), fixes))
    first = doc["levels"][0]
    bad_lv = [lv for lv in doc["levels"] if lv.get("status") == "declined"]
    objs = [(str(lv["level"]), lv["obj"]) for lv in doc["levels"] if lv.get("obj")]
    bad = None
    if objs and not bad_lv:
        doc["guard"], bad = _guard_levels(cli, inp, out, objs, V0, F0, a.timeout, a.guard_min_silhouette,
                                         {lv["level"]: lv for lv in doc["levels"]})
    for lv in doc["levels"]:
        for failure in lv.get("cook_failures", []):
            print(f"structure: WARNING level {lv['level']} cook failed: {failure}", file=sys.stderr)
    if bad_lv:  # FYM-FS1b budget / watertight guard (c): no mesh, exit 10: the router takes another arm
        doc["status"] = "declined"
        doc["mesh"] = None
        doc["decision"] = {**dec, "found": dec["found"], "declined_level": bad_lv[0]["level"],
                           "why": f"level {bad_lv[0]['level']}: {bad_lv[0]['declined_why']}"}
        (out / "program.json").write_text(_dump(doc))
        print(json.dumps({"status": "declined", "level": bad_lv[0]["level"], "why": bad_lv[0]["declined_why"]}))
        return EXIT_DECLINED
    ok = all(lv["obj"] for lv in doc["levels"])
    if bad is not None:
        doc["status"] = "declined"
        doc["mesh"] = None
        doc["decision"] = {**dec, "declined_level": bad["level"], "why": _guard_why(bad)}
        (out / "program.json").write_text(_dump(doc))
        print(json.dumps({"status": "declined", "level": bad["level"], "why": doc["decision"]["why"]}))
        return EXIT_DECLINED
    if first["obj"]:
        shutil.copyfile(out / first["obj"], out / "structure.obj")
        if a.copy_to is not None:
            write_mesh_copy(out / "structure.obj", a.copy_to)
    doc["status"] = "ok" if ok else "no_mesh"
    doc["mesh"] = "structure.obj" if first["obj"] else None
    (out / "program.json").write_text(_dump(doc))
    print(json.dumps({"status": doc["status"], "levels": [[lv["level"], lv["tris"]] for lv in doc["levels"]],
                      "explained_visible_share": dec["explained_visible_share"]}))
    return EXIT_OK if ok else EXIT_NO_MESH


def _partial_view(an: dict[str, Any]) -> list[dict[str, Any]]:
    """FYM-FS13 report: one row per region proposal (term, parameters, shares, residual, verdict)."""
    import terms_engine as TE
    w = an["w"]
    rows = []
    for i, p in enumerate(TE.partial_props(an)):
        rows.append({"id": i, "component": p["component"], "term": p["kind"], "params": p["params"],
                     "faces": int(len(p["faces"])), "face_share_of_component": p["face_share"],
                     "area_share_of_component": p["area_share"],
                     "visible_share": float(w[p["faces"]].sum() / an["visible_area"]),
                     "residual_h": p["residual"], "accepted": p["accepted"], "drawn_if_accepted": p["emittable"],
                     "why": p["why"]})
    return rows


def _run_scene(a, inp: Path, out: Path, cli: Path, fixes: tuple[str, ...], levels, V0, F0) -> int:
    """FYM-FS6 --split parts: scene split -> terms -> residual voxel -> ONE watertight object (scene_engine.py)."""
    import time
    import numpy as np
    import fym_io
    import scene_engine as SE
    import terms as T
    out.mkdir(parents=True, exist_ok=True)
    work = out / "work"
    work.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    vis = None
    if "visible" in fixes:
        welded = work / "input_welded.glb"
        fym_io.write_glb_vf(welded, V0, F0)
        vis = fym_io.visibility_scores(cli, welded, len(F0), work, timeout_s=max(10, a.timeout - 10))
    an = SE.analyse_scene(np.asarray(V0, float), np.asarray(F0, np.int64), vis,
                          log=lambda m: print(f"scene: {m}", file=sys.stderr))
    SE.save_face_parts(an, out / "scene_parts.npz")
    sdoc = SE.scene_doc(an)
    found = len(an["terms"]) > 0 and sdoc["explained_area_share"] >= DECLINE_SHARE
    dec = {"found": found, "explained_visible_share": sdoc["explained_area_share"], "accepted_terms": len(an["terms"]),
           "line": DECLINE_SHARE}
    doc: dict[str, Any] = {
        "schema": "fymesher.structure_program/2", "engine": "terms", "split": "parts", "input": inp.name,
        "input_sha256": _sha256(inp), "input_faces_welded": int(len(F0)), "fixes": sorted(fixes), "decision": dec,
        "families": sorted(T.families()), "scene": sdoc, "face_parts": "scene_parts.npz"}
    print(f"scene: analyse took {time.time() - t0:.1f} s", file=sys.stderr)  # clocks never go into program.json
    if a.probe or (a.decline_exit and not found):
        doc["status"] = "probe" if a.probe else "declined"
        (out / "program.json").write_text(_dump(doc))
        return EXIT_OK if a.probe else EXIT_DECLINED
    if levels is None:
        levels = [None if a.min else int(a.budget)]
    doc["levels"] = []
    for b in levels:
        lv = SE.emit_scene_level(an, b, out, "min" if b is None else str(int(b)), cli, max(30, a.timeout - 30),
                                 log=lambda m: print(f"scene: {m}", file=sys.stderr))
        doc["levels"].append(lv)
    print(f"scene: analyse + levels took {time.time() - t0:.1f} s", file=sys.stderr)
    bad_lv = [lv for lv in doc["levels"] if lv.get("status") == "declined"]
    if bad_lv:
        doc["status"] = "declined"
        doc["mesh"] = None
        doc["decision"] = {**dec, "declined_level": bad_lv[0]["level"], "why": bad_lv[0]["declined_why"]}
        (out / "program.json").write_text(_dump(doc))
        print(json.dumps({"status": "declined", "level": bad_lv[0]["level"], "why": bad_lv[0]["declined_why"]}))
        return EXIT_DECLINED
    first = doc["levels"][0]
    objs = [(str(lv["level"]), lv["obj"]) for lv in doc["levels"] if lv.get("obj")]
    doc["guard"], bad = _guard_levels(cli, inp, out, objs, V0, F0, a.timeout,
                                         a.guard_min_silhouette)  # FYM-FS12 output guard
    if bad is not None:
        doc["status"] = "declined"
        doc["mesh"] = None
        doc["decision"] = {**dec, "declined_level": bad["level"], "why": _guard_why(bad)}
        (out / "program.json").write_text(_dump(doc))
        print(json.dumps({"status": "declined", "level": bad["level"], "why": doc["decision"]["why"]}))
        return EXIT_DECLINED
    shutil.copyfile(out / first["obj"], out / "structure.obj")
    if a.copy_to is not None:
        write_mesh_copy(out / "structure.obj", a.copy_to)
    doc["status"] = "ok"
    doc["mesh"] = "structure.obj"
    (out / "program.json").write_text(_dump(doc))
    print(json.dumps({"status": "ok", "levels": [[lv["level"], lv["tris"], lv["components"]] for lv in doc["levels"]],
                      "explained": sdoc["explained_area_share"], "terms": [t["family"] for t in sdoc["terms"]]}))
    return EXIT_OK


if __name__ == "__main__":
    sys.exit(main())
