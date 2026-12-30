#!/usr/bin/env python3
"""FYM-BK3v: three synthetic glTF low meshes for the tangent-basis check (positions, normals, UV0, triangles):
mirrored.glb (a curved strip whose right half mirrors the left half's UVs), hardcube.glb (a cube with split normals:
24 corners, one UV square per face), degenerate.glb (a bumped grid with one zero-area and one zero-UV-area triangle).

    python3 bk3v_tangent_fixtures.py <out_dir>
"""
import json
import struct
import sys
from pathlib import Path

import numpy as np


def write_glb(path, pos, nrm, uv, tri):
    pos, nrm, uv = (np.asarray(x, np.float32) for x in (pos, nrm, uv))
    idx = np.asarray(tri, np.uint32).reshape(-1)
    blobs = [pos.tobytes(), nrm.tobytes(), uv.tobytes(), idx.tobytes()]
    views, off, bin_ = [], 0, b""
    for b in blobs:
        views.append({"buffer": 0, "byteOffset": off, "byteLength": len(b)})
        bin_ += b + b"\0" * ((-len(b)) % 4)
        off = len(bin_)
    acc = [
        {"bufferView": 0, "componentType": 5126, "count": len(pos), "type": "VEC3", "min": pos.min(0).tolist(), "max": pos.max(0).tolist()},
        {"bufferView": 1, "componentType": 5126, "count": len(nrm), "type": "VEC3"},
        {"bufferView": 2, "componentType": 5126, "count": len(uv), "type": "VEC2"},
        {"bufferView": 3, "componentType": 5125, "count": len(idx), "type": "SCALAR"},
    ]
    g = {"asset": {"version": "2.0"}, "scene": 0, "scenes": [{"nodes": [0]}], "nodes": [{"mesh": 0}],
         "meshes": [{"primitives": [{"attributes": {"POSITION": 0, "NORMAL": 1, "TEXCOORD_0": 2}, "indices": 3}]}],
         "accessors": acc, "bufferViews": views, "buffers": [{"byteLength": len(bin_)}]}
    js = json.dumps(g).encode()
    js += b" " * ((-len(js)) % 4)
    out = struct.pack("<III", 0x46546C67, 2, 12 + 8 + len(js) + 8 + len(bin_))
    out += struct.pack("<II", len(js), 0x4E4F534A) + js + struct.pack("<II", len(bin_), 0x004E4942) + bin_
    Path(path).write_bytes(out)


def grid(nx, ny, f):
    P, N, U, T = [], [], [], []
    for j in range(ny + 1):
        for i in range(nx + 1):
            x, y = i / nx, j / ny
            p, n, u = f(x, y)
            P.append(p); N.append(n); U.append(u)
    for j in range(ny):
        for i in range(nx):
            a = j * (nx + 1) + i
            T += [[a, a + 1, a + nx + 2], [a, a + nx + 2, a + nx + 1]]
    return P, N, U, T


def bump(x, y):
    z = 0.15 * np.sin(3 * x) * np.cos(2 * y)
    dzdx, dzdy = 0.45 * np.cos(3 * x) * np.cos(2 * y), -0.3 * np.sin(3 * x) * np.sin(2 * y)
    n = np.array([-dzdx, -dzdy, 1.0]); n /= np.linalg.norm(n)
    return [x, y, z], n.tolist()


def main():
    out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
    # mirrored: u runs 0 -> 0.5 -> 0 across the strip (the right half's chart is the left half mirrored)
    P, N, U, T = grid(8, 4, lambda x, y: (*bump(x, y), [0.5 - abs(x - 0.5), y]))
    write_glb(out / "mirrored.glb", [[p[0], p[2], -p[1]] for p in P], [[n[0], n[2], -n[1]] for n in N], U, T)
    # hard cube
    P, N, U, T = [], [], [], []
    for ax in range(3):
        for s in (-1, 1):
            n = [0, 0, 0]; n[ax] = s
            a1, a2 = [(ax + 1) % 3, (ax + 2) % 3]
            base = len(P)
            for (u, v) in ((0, 0), (1, 0), (1, 1), (0, 1)):
                p = [0, 0, 0]; p[ax] = s * 0.5; p[a1] = u - 0.5; p[a2] = v - 0.5
                P.append(p); N.append(n); U.append([0.02 + (ax * 2 + (s > 0)) * 0.16 + 0.14 * u, 0.1 + 0.8 * v])
            q = [[base, base + 1, base + 2], [base, base + 2, base + 3]]
            T += q if s > 0 else [[t[0], t[2], t[1]] for t in q]
    write_glb(out / "hardcube.glb", P, N, U, T)
    # degenerate
    P, N, U, T = grid(6, 6, lambda x, y: (*bump(x, y), [x, y]))
    P = [list(p) for p in P]; U = [list(u) for u in U]
    P.append(list(P[3])); N.append(list(N[3])); U.append([0.97, 0.97])
    T.append([3, len(P) - 1, 3])  # zero area (two coincident corners)
    # zero UV area: the third corner's UV is the midpoint of the other two (collinear in UV, not in 3D)
    U.append([(U[10][0] + U[17][0]) / 2, (U[10][1] + U[17][1]) / 2])
    P.append([P[10][0], P[10][1], P[10][2] + 0.05]); N.append(list(N[10]))
    T.append([10, 17, len(P) - 1])
    write_glb(out / "degenerate.glb", [[p[0], p[2], -p[1]] for p in P], [[n[0], n[2], -n[1]] for n in N], U, T)
    print("ok")


if __name__ == "__main__":
    main()
