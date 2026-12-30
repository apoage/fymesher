#!/usr/bin/env python3
"""Double-shell icosphere: an outer icosphere of radius 1 plus an inner copy scaled by 0.97 (same winding).

Each shell gets SUBDIV midpoint subdivisions of the icosahedron (vertices pushed to the sphere), so the mesh has
2 * 20 * 4^SUBDIV triangles: 6 -> 163,840 (ds_ico6), 8 -> 2,621,440 (ds_ico8) in docs/perf/visibility_*.csv.
Every inner face is enclosed, so `fymesher visibility` must report the inner shell as never seen: count share 0.5,
area share 0.97^2 / (1 + 0.97^2) = 0.4848.

Output: .glb (POSITION float32 + uint32 indices, the format of the perf rows) or .obj (positions printed with
repr(), i.e. exact f64: use it with --offset / --scale for translation and scale probes; a GLB is float32).
No randomness and no seed: the same arguments give the same bytes (`--check` builds the mesh twice and compares).
Needs numpy. Example:

  python3 scripts/perf/double_shell_ico.py ds_ico6.glb 6
  python3 scripts/perf/double_shell_ico.py ds3_far.obj 3 --offset 1e6 1e6 1e6
"""
import argparse
import hashlib
import json
import struct
import sys

import numpy as np

ICO_F = [[0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11], [1, 5, 9], [5, 11, 4], [11, 10, 2], [10, 7, 6],
         [7, 1, 8], [3, 9, 4], [3, 4, 2], [3, 2, 6], [3, 6, 8], [3, 8, 9], [4, 9, 5], [2, 4, 11], [6, 2, 10],
         [8, 6, 7], [9, 8, 1]]


def double_shell(sub: int, scale: float = 1.0, offset=(0.0, 0.0, 0.0)):
    """(V (n,3) float64, F (m,3) int64): outer shell first, then the inner copy (vertex ids + len(outer))."""
    g = (1 + 5 ** 0.5) / 2
    v = np.array([[-1, g, 0], [1, g, 0], [-1, -g, 0], [1, -g, 0], [0, -1, g], [0, 1, g], [0, -1, -g], [0, 1, -g],
                  [g, 0, -1], [g, 0, 1], [-g, 0, -1], [-g, 0, 1]], float)
    f = np.array(ICO_F)
    v /= np.linalg.norm(v, axis=1)[:, None]
    for _ in range(sub):
        e = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
        k = np.sort(e, axis=1)
        uk, inv = np.unique(k[:, 0] * len(v) + k[:, 1], return_inverse=True)
        a, b = uk // len(v), uk % len(v)
        m = v[a] + v[b]
        m /= np.linalg.norm(m, axis=1)[:, None]
        mid = len(v) + inv.reshape(3, -1).T  # ab, bc, ca per face
        v = np.vstack([v, m])
        A, B, C = f[:, 0], f[:, 1], f[:, 2]
        ab, bc, ca = mid[:, 0], mid[:, 1], mid[:, 2]
        f = np.concatenate([np.stack([A, ab, ca], 1), np.stack([B, bc, ab], 1), np.stack([C, ca, bc], 1),
                            np.stack([ab, bc, ca], 1)])
    V = np.vstack([v, v * 0.97])
    if scale != 1.0 or any(o != 0.0 for o in offset):  # untouched otherwise (keeps -0.0 and the perf-row bytes)
        V = V * scale + np.asarray(offset, float)
    return V, np.vstack([f, f + len(v)])


def glb_bytes(V, F) -> bytes:
    V, F = V.astype("<f4"), F.astype("<u4")
    pb, ib = V.tobytes(), F.tobytes()
    binc = pb + ib
    js = {"asset": {"version": "2.0"}, "scene": 0, "scenes": [{"nodes": [0]}], "nodes": [{"mesh": 0}],
          "meshes": [{"primitives": [{"attributes": {"POSITION": 0}, "indices": 1}]}],
          "buffers": [{"byteLength": len(binc)}],
          "bufferViews": [{"buffer": 0, "byteOffset": 0, "byteLength": len(pb)},
                          {"buffer": 0, "byteOffset": len(pb), "byteLength": len(ib)}],
          "accessors": [{"bufferView": 0, "componentType": 5126, "count": len(V), "type": "VEC3",
                         "min": V.min(0).tolist(), "max": V.max(0).tolist()},
                        {"bufferView": 1, "componentType": 5125, "count": F.size, "type": "SCALAR"}]}
    j = json.dumps(js).encode()
    j += b" " * (-len(j) % 4)
    return (b"glTF" + struct.pack("<II", 2, 12 + 8 + len(j) + 8 + len(binc)) + struct.pack("<I", len(j)) + b"JSON" + j
            + struct.pack("<I", len(binc)) + b"BIN\0" + binc)


def obj_bytes(V, F) -> bytes:
    lines = [f"v {x!r} {y!r} {z!r}" for x, y, z in V.tolist()]
    lines += [f"f {a + 1} {b + 1} {c + 1}" for a, b, c in F.tolist()]
    return ("\n".join(lines) + "\n").encode()


def build(out: str, sub: int, scale: float, offset) -> bytes:
    V, F = double_shell(sub, scale, offset)
    return glb_bytes(V, F) if out.lower().endswith(".glb") else obj_bytes(V, F)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                 epilog="2 * 20 * 4^SUBDIV triangles; expected hidden area share 0.97^2/(1+0.97^2) = 0.4848",
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out", help="output path, .glb (float32) or .obj (exact f64 text)")
    ap.add_argument("subdiv", type=int, help="midpoint subdivisions per shell, 0..9")
    ap.add_argument("--scale", type=float, default=1.0, help="multiply every coordinate (after building; default 1)")
    ap.add_argument("--offset", type=float, nargs=3, default=(0.0, 0.0, 0.0), metavar=("X", "Y", "Z"),
                    help="then add this offset (default 0 0 0)")
    ap.add_argument("--check", action="store_true", help="build twice, require identical bytes, print the sha256")
    a = ap.parse_args(argv)
    if not a.out.lower().endswith((".glb", ".obj")):
        ap.error(f"output '{a.out}': expected a .glb or .obj path")
    if not 0 <= a.subdiv <= 9:
        ap.error(f"subdiv {a.subdiv}: expected 0..9 (9 = 10.5 M triangles)")
    if not (np.isfinite(a.scale) and a.scale > 0 and all(np.isfinite(a.offset))):
        ap.error("--scale must be a finite number > 0 and --offset finite")
    data = build(a.out, a.subdiv, a.scale, a.offset)
    if a.check and build(a.out, a.subdiv, a.scale, a.offset) != data:
        print("double_shell_ico: two builds differ (not deterministic)", file=sys.stderr)
        return 1
    with open(a.out, "wb") as fh:
        fh.write(data)
    n = 40 * 4 ** a.subdiv
    print(f"{a.out}: {n} triangles" + (f", sha256 {hashlib.sha256(data).hexdigest()} (built twice, identical)" if a.check else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
