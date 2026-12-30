"""Route B2 of the FYM-B3 bake study: give a reduced mesh UVs with OUR UV map (scripts/spikes/uv, default settings:
fold off, deterministic bitmask packer) and write an OBJ with those UVs for scripts/bake/bake.py --unwrap none.

    python3 scripts/bake/study/uv_ours.py --low LOW --high SOURCE --out OUT.obj --fymesher BIN [--atlas 2048 --pad 8]

The source (textured) model is attached as `highres_ref` so the spike's texture-signal step samples the ORIGINAL
texture, exactly as the spike's own benchmark does for decimated meshes (mesh_io.decimate_rich_mesh).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

UV_DIR = Path(__file__).resolve().parents[2] / "spikes" / "uv"
sys.path.insert(0, str(UV_DIR))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--low", required=True)
    ap.add_argument("--high", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--fymesher", required=True)
    ap.add_argument("--atlas", type=int, default=2048)
    ap.add_argument("--pad", type=int, default=8)
    a = ap.parse_args(argv)

    from scipy.spatial import cKDTree

    from mesh_io import RichMesh, export_uv_obj, load_rich_mesh
    from run_uv_spike import run_ours_uv_pipeline
    from uv_common import build_edge_topology, compute_face_visibility

    t0 = time.time()
    hi = load_rich_mesh(a.high, name="high")
    lo = load_rich_mesh(a.low, name="low")
    if hi.n_materials > 1:
        _, nn = cKDTree(hi.V[hi.F].mean(1)).query(lo.V[lo.F].mean(1))
        fmat = hi.face_mat[nn]
    else:
        fmat = np.zeros(len(lo.F), dtype=np.int64)
    mesh = RichMesh(name="low", V=lo.V, F=lo.F, face_mat=fmat, materials=hi.materials, orig_uv_corners=None,
                    orig_vertex_rgb=None, has_texture=hi.has_texture, source_path=str(a.low),
                    highres_ref=hi if hi.has_texture else None)
    wd = Path(a.out).parent
    topo = build_edge_topology(mesh.F)
    vis = compute_face_visibility(mesh.V, mesh.F, fymesher_bin=a.fymesher, work_dir=wd)
    pipe = run_ours_uv_pipeline(mesh, topo, vis, fold=False, atlas_res=a.atlas, padding_px=a.pad, packer="auto")
    uvc = np.asarray(pipe["pack_info"]["uv_corners"], dtype=np.float64)
    if uvc.size and (uvc.min() < 0.0 or uvc.max() > 1.0):
        uvc = np.clip(uvc, 0.0, 1.0)
    export_uv_obj(a.out, mesh.V, mesh.F, uvc)
    import resource

    rss_kb = max(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss, resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss)
    rep = {"faces": int(len(mesh.F)), "charts": int(len(pipe["unwrap_info"]["charts"])), "seconds": round(time.time() - t0, 2),
           "peak_rss_mb": round(rss_kb / 1024.0, 1)}
    Path(a.out).with_suffix(".json").write_text(json.dumps(rep))
    print(json.dumps(rep))
    return 0


if __name__ == "__main__":
    sys.exit(main())
