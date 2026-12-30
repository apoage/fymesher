"""M2 gate item 1 (rework-1, v02 of crosscheck_m2_v01.py): Rust (fymesher.cross_field, sparse Cholesky) vs JAX
(jax_fields.field_m2, own build + CG) on the exact feature set a `fymesher field` run used (<field dir>/features.json,
after thinning), handed to both. No welding: the GLB's arrays are the mesh.
python -I crosscheck_m2_v02.py <mesh.glb> <field dir> <out.json (new)> [params_json]"""
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import glb_np  # noqa: E402
import fymesher  # noqa: E402
from jax_fields import field_m2  # noqa: E402

mesh, fdir, out = sys.argv[1:4]
params = json.loads(sys.argv[4]) if len(sys.argv) > 4 else None
if os.path.exists(out):
    raise SystemExit("exists " + out)
V, F = glb_np.load(mesh)
t0 = time.time()
E = np.array(json.load(open(os.path.join(fdir, "features.json")))["edges"], np.int64).reshape(-1, 2)
t1 = time.time()
d_r, hard_r, soft_r, rep = fymesher.cross_field(V, F, E, json.dumps(params) if params else None)
t2 = time.time()
d_j, geo, (hard_j, alpha_j, q_j), info = field_m2.field(V, F, E, params)
t3 = time.time()
diff = field_m2.angle_diff_deg(d_r, d_j, geo)
hm_r, hm_j = ~np.isnan(hard_r[:, 0]), ~np.isnan(hard_j.real)
res = {"mesh": mesh, "field_dir": fdir, "faces": int(len(F)), "feature_edges": int(len(E)), "params": params,
       "hard_mask_equal": bool(np.array_equal(hm_r, hm_j)),
       "hard_max_abs_diff": float(np.abs(hard_r[hm_j, 0] + 1j * hard_r[hm_j, 1] - hard_j[hm_j]).max()) if hm_j.any() else 0.0,
       "alpha_max_rel_diff": float((np.abs(soft_r[:, 0] - alpha_j) / np.maximum(np.abs(alpha_j), 1e-12)).max()),
       "angle_diff_deg": {"max": float(diff.max()), "p99": float(np.percentile(diff, 99)), "mean": float(diff.mean()),
                          "faces_over_1deg": int((diff > 1.0).sum())},
       "jax_cg": info, "seconds": {"features_load": t1 - t0, "field_rust": t2 - t1, "field_jax": t3 - t2},
       "rust_report": {k: v for k, v in json.loads(rep).items() if k in ("singularities", "align_chord", "align_raw")}}
with open(out, "x") as f:
    json.dump(res, f, indent=1)
print(json.dumps(res))
