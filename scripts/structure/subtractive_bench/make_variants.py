"""FYM-FS7: the noise and voxel variants of the GT shapes (needs the fymesher CLI; run after gen_shapes.py).

noise: `fymesher remesh --target-rel ISO_REL` (feature-preserving isotropic triangles: the CAD tessellation has
       slivers whose normals any noise would shred) + isotropic Gaussian noise, sigma = 0.002 x diag / sqrt(3) per axis
       (the S1b spike's convention, scripts/spikes/structure/gen_testset.py), seeded per shape;
voxel: `fymesher voxel --cell VOXEL_REL x longest side` (surface nets of the clean mesh, rounded edges).

    python make_variants.py SHAPES_DIR FYMESHER_BIN [--only a,b]
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from gen_shapes import save_obj  # noqa: E402

ISO_REL = 0.006
NOISE = 0.002
VOXEL_REL = 0.006


def load_obj(p: Path):
    V, F = [], []
    for line in open(p):
        if line.startswith("v "):
            V.append([float(x) for x in line.split()[1:4]])
        elif line.startswith("f "):
            F.append([int(x.split("/")[0]) - 1 for x in line.split()[1:4]])
    return np.asarray(V), np.asarray(F, np.int64)


def main() -> int:
    d, cli = Path(sys.argv[1]), sys.argv[2]
    only = sys.argv[sys.argv.index("--only") + 1].split(",") if "--only" in sys.argv else None
    gt = json.loads((d / "gt.json").read_text())
    for name in sorted(gt)[:40]:
        if only and name not in only:
            continue
        clean = d / f"{name}_clean.obj"
        iso = d / f"{name}_iso.obj"
        subprocess.run([cli, "remesh", str(clean), "-o", str(iso), "--target-rel", str(ISO_REL)], check=True,
                       capture_output=True, timeout=900)
        V, F = load_obj(iso)
        diag = float(np.linalg.norm(V.max(0) - V.min(0)))
        rng = np.random.default_rng(sum(map(ord, name)))
        save_obj(d / f"{name}_noise.obj", V + rng.normal(scale=NOISE * diag / np.sqrt(3), size=V.shape), F)
        iso.unlink()
        Vc, _ = load_obj(clean)
        cell = VOXEL_REL * float((Vc.max(0) - Vc.min(0)).max())
        subprocess.run([cli, "voxel", str(clean), "-o", str(d / f"{name}_voxel.obj"), "--cell", f"{cell:.6g}"],
                       check=True, capture_output=True, timeout=900)
        print(name, len(F), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
