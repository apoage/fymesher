#!/usr/bin/env python3
"""FYM-FS2: nice UVs from the function search, one command.

    python3 scripts/structure_uv/unwrap.py --in DIR --out model_uv.glb [--unique] [--texel-density N]

DIR is the function arm's output directory: one mesh (mesh.glb | mesh.obj | the first *.obj / *.glb) and one program
file (program.json | analysis.json | analysis_cache.json | *.truth.json | *_prog.json: the found terms; see terms.py
for the accepted shapes). Writes the GLB with TEXCOORD_0 (UV0: readable; identical / mirrored terms stacked on one
chart unless --unique) and TEXCOORD_1 (UV1: every chart unique, tightly packed, same seams) and `uv_report.json` next
to it (per chart: term id, class, area, stretch, instance group). Faces no term explains get the placeholder unwrap
(residual.py: Blender Smart UV when Blender is found, else a box projection) in their own band of UV0.

Exit codes: 0 ok, 2 bad input (missing dir / mesh / program, unreadable file), 1 internal failure.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

SCRIPTS_DIR = str(Path(__file__).resolve().parents[1])
if SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, SCRIPTS_DIR)
from structure_uv import pipeline as PL  # noqa: E402
from structure_uv import terms as TM  # noqa: E402

MESH_NAMES = ("mesh.glb", "mesh.obj", "mesh.gltf")
PROG_NAMES = ("program.json", "analysis.json", "analysis_cache.json")


def find_inputs(d: Path) -> tuple[Path, Path]:
    mesh = next((d / n for n in MESH_NAMES if (d / n).is_file()), None)
    if mesh is None:
        c = sorted(p for p in d.iterdir() if p.suffix.lower() in (".obj", ".glb", ".gltf") and "_uv" not in p.stem)
        mesh = c[0] if c else None
    prog = next((d / n for n in PROG_NAMES if (d / n).is_file()), None)
    if prog is None:
        c = sorted(list(d.glob("*.truth.json")) + list(d.glob("*_prog.json")) + list(d.glob("*_analysis.json")))
        prog = c[0] if c else None
    if mesh is None:
        raise FileNotFoundError(f"{d}: no mesh (mesh.glb / mesh.obj / *.obj / *.glb)")
    if prog is None:
        raise FileNotFoundError(f"{d}: no program file (program.json / analysis.json / *.truth.json / *_prog.json)")
    return mesh, prog


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--in", dest="inp", required=True, help="function arm output directory (mesh + program file)")
    ap.add_argument("--out", required=True, help="output .glb (TEXCOORD_0 readable, TEXCOORD_1 packed)")
    ap.add_argument("--unique", action="store_true", help="every term its own chart in UV0 (no instance stacking)")
    ap.add_argument("--texel-density", type=float, default=None,
                    help="texels per model unit on a --tex-size texture (default: the largest that fits UV0 in [0,1])")
    ap.add_argument("--tex-size", type=int, default=1024, help="texture side the margins and density refer to (default 1024)")
    ap.add_argument("--margin-px", type=float, default=4.0, help="gap between charts in texels (default 4)")
    ap.add_argument("--residual", choices=["auto", "blender", "planar"], default="auto",
                    help="placeholder unwrap for faces no term explains (default auto: Blender Smart UV if found)")
    ap.add_argument("--fymesher-bin", default=None, help="fymesher CLI for visibility scores (default $FYMESHER_BIN / PATH)")
    ap.add_argument("--mesh", default=None, help="override the mesh file inside --in")
    ap.add_argument("--program", default=None, help="override the program file inside --in")
    ap.add_argument("--report", default=None, help="report path (default: uv_report.json next to --out)")
    a = ap.parse_args(argv)
    t0 = time.time()
    d = Path(a.inp)
    out = Path(a.out)
    try:
        if not d.is_dir():
            raise FileNotFoundError(f"--in {d}: not a directory")
        mesh_p, prog_p = find_inputs(d)
        if a.mesh:
            mesh_p = Path(a.mesh)
        if a.program:
            prog_p = Path(a.program)
        if a.texel_density is not None and a.texel_density <= 0:
            raise ValueError("--texel-density must be > 0")
        if out.suffix.lower() != ".glb":
            raise ValueError("--out must end in .glb")
        V, F = PL.load_mesh(mesh_p)
        bundle = json.loads(prog_p.read_text())
        terms, tinfo = TM.terms_from_bundle(bundle)
    except (FileNotFoundError, ValueError, KeyError, json.JSONDecodeError, OSError) as e:
        print(f"unwrap: error: {e}", file=sys.stderr)
        return 2
    cli = PL.find_cli(a.fymesher_bin)
    vis, vis_src = PL.visibility(V, F, cli)
    res = PL.unwrap(V, F, terms, vis, unique=a.unique, texel_density=a.texel_density, tex_size=a.tex_size,
                    margin_px=a.margin_px, residual_backend=a.residual)
    out.parent.mkdir(parents=True, exist_ok=True)
    glb = PL.write_glb(out, V, F, res["uv0"], res["uv1"])
    rep = dict(res["report"])
    rep.update({"input_mesh": mesh_p.name, "program_file": prog_p.name, "program_source": tinfo["source"],
                "skipped_term_types": tinfo["skipped_types"], "visibility": vis_src, "glb": glb,
                "seconds": round(time.time() - t0, 2)})
    rp = Path(a.report) if a.report else out.parent / "uv_report.json"
    rp.write_text(json.dumps(rep, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))
    print(json.dumps({"out": str(out), "report": str(rp), "terms": len(terms), "groups": len(res["groups"]),
                      "explained_area_share": round(rep["explained_area_share"], 4), "charts": len(rep["charts"]),
                      "residual_backend": rep["residual_backend"], "overflow": rep["uv0"]["overflow"]}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
