#!/usr/bin/env python3
"""FYM-FS5 oracle split: write the input's triangles of each true part (labels.npz from scene_score.py label) as its own OBJ.

    python crop_parts.py <variant dir> <out dir>

A diagnostic, not an arm: it hands every function arm the split the owner's scene needs (fused-component split is a
gap of today's code), so parameter recovery can be measured per part. Crops are open surfaces at the joins.
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from scene_common import PARTS, read_obj, triangulate, write_obj  # noqa: E402


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    vdir, out = Path(argv[0]), Path(argv[1])
    out.mkdir(parents=True, exist_ok=True)
    V, F = read_obj(vdir / "input.obj")
    T = triangulate(F)
    lab = np.load(vdir / "labels.npz")["labels"]
    rep = {}
    for i, p in enumerate(PARTS):
        Tp = T[lab == i]
        used, inv = np.unique(Tp, return_inverse=True)
        write_obj(out / f"{p}.obj", V[used], inv.reshape(-1, 3).tolist())
        rep[p] = int(len(Tp))
    print(json.dumps(rep))
    return 0


if __name__ == "__main__":
    sys.exit(main())
