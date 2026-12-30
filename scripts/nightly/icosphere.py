"""Stand-in inputs for the nightly (numpy).

  icosphere.py OUT.ply SUBDIV     a unit icosphere with SUBDIV subdivisions as binary PLY
  icosphere.py --texture IO.glb   give a GLB that has UVs a material with an embedded base-colour PNG
"""
import json
import struct
import sys
import zlib

import numpy as np


def png(size=64) -> bytes:
    """An RGB checker board."""
    rows = b"".join(b"\0" + bytes(c for x in range(size) for c in ((200, 120, 60) if (x // 8 + y // 8) % 2 else (40, 90, 160)))
                    for y in range(size))
    chunk = lambda tag, data: struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data))
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", size, size, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(rows)) + chunk(b"IEND", b""))


def texture(path):
    data = open(path, "rb").read()
    jlen = struct.unpack_from("<I", data, 12)[0]
    doc = json.loads(data[20:20 + jlen])
    blob = data[28 + jlen:]
    blob += bytes(-len(blob) % 4)
    img = png()
    doc["bufferViews"].append({"buffer": 0, "byteOffset": len(blob), "byteLength": len(img)})
    blob += img + bytes(-len(img) % 4)
    doc["buffers"][0]["byteLength"] = len(blob)
    doc["images"] = [{"bufferView": len(doc["bufferViews"]) - 1, "mimeType": "image/png"}]
    doc["textures"] = [{"source": 0}]
    doc["materials"] = [{"name": "checker", "pbrMetallicRoughness": {"baseColorTexture": {"index": 0}}}]
    for mesh in doc["meshes"]:
        for prim in mesh["primitives"]:
            assert "TEXCOORD_0" in prim["attributes"], "no UVs to hang a texture on"
            prim["material"] = 0
    j = json.dumps(doc).encode()
    j += b" " * (-len(j) % 4)
    with open(path, "wb") as out:
        out.write(struct.pack("<4sII", b"glTF", 2, 28 + len(j) + len(blob)) + struct.pack("<I4s", len(j), b"JSON") + j
                  + struct.pack("<I4s", len(blob), b"BIN\0") + blob)


if sys.argv[1] == "--texture":
    texture(sys.argv[2])
    sys.exit(0)
t = (1 + 5 ** 0.5) / 2
v = np.array([(-1,t,0),(1,t,0),(-1,-t,0),(1,-t,0),(0,-1,t),(0,1,t),(0,-1,-t),(0,1,-t),(t,0,-1),(t,0,1),(-t,0,-1),(-t,0,1)], float)
v /= np.linalg.norm(v, axis=1)[:, None]
f = np.array([(0,11,5),(0,5,1),(0,1,7),(0,7,10),(0,10,11),(1,5,9),(5,11,4),(11,10,2),(10,7,6),(7,1,8),(3,9,4),(3,4,2),(3,2,6),(3,6,8),(3,8,9),(4,9,5),(2,4,11),(6,2,10),(8,6,7),(9,8,1)], np.int64)
for _ in range(int(sys.argv[2])):
    e = np.sort(np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), axis=1)
    u, inv = np.unique(e, axis=0, return_inverse=True)
    mid = v[u[:, 0]] + v[u[:, 1]]
    mid /= np.linalg.norm(mid, axis=1)[:, None]
    ab, bc, ca = (inv.reshape(3, -1) + len(v))
    v = np.concatenate([v, mid])
    a, b, c = f.T
    f = np.concatenate([np.stack(x, 1) for x in ((a, ab, ca), (b, bc, ab), (c, ca, bc), (ab, bc, ca))])
with open(sys.argv[1], "wb") as out:
    out.write(("ply\nformat binary_little_endian 1.0\nelement vertex %d\nproperty float x\nproperty float y\nproperty float z\n"
               "element face %d\nproperty list uchar int vertex_indices\nend_header\n" % (len(v), len(f))).encode())
    out.write(v.astype("<f4").tobytes())
    rec = np.empty(len(f), dtype=[("n", "u1"), ("i", "<i4", 3)])
    rec["n"], rec["i"] = 3, f
    out.write(rec.tobytes())
print(len(v), len(f))
