"""Read a fymesher GLB (POSITION + indices) into numpy; tiny helper for diagnostics."""
import json, struct, numpy as np
def load(path):
    b = open(path, 'rb').read()
    jl = struct.unpack('<I', b[12:16])[0]
    js = json.loads(b[20:20 + jl])
    bin_ = b[20 + jl + 8:]
    acc = js['accessors']; bv = js['bufferViews']
    def arr(i, dt, w):
        a = acc[i]; v = bv[a['bufferView']]
        o = v.get('byteOffset', 0) + a.get('byteOffset', 0)
        return np.frombuffer(bin_, dt, a['count'] * w, o).reshape(-1, w) if w > 1 else np.frombuffer(bin_, dt, a['count'], o)
    p = js['meshes'][0]['primitives'][0]
    V = arr(p['attributes']['POSITION'], np.float32, 3).astype(np.float64)
    ia = acc[p['indices']]
    dt = {5125: np.uint32, 5123: np.uint16}[ia['componentType']]
    F = arr(p['indices'], dt, 1).astype(np.int64).reshape(-1, 3)
    return V, F


def save(path, V, F):
    """Write positions + indices as a minimal GLB (same layout as fymesher's writer)."""
    V = np.ascontiguousarray(V, np.float32)
    F = np.ascontiguousarray(F, np.uint32)
    pb = V.tobytes()
    ib = F.tobytes()
    binb = pb + ib
    binb += b'\0' * (-len(binb) % 4)
    js = {"asset": {"version": "2.0", "generator": "fymesher tools/glb_np.py"}, "scene": 0, "scenes": [{"nodes": [0]}],
          "nodes": [{"mesh": 0}], "meshes": [{"primitives": [{"attributes": {"POSITION": 0}, "indices": 1, "mode": 4}]}],
          "buffers": [{"byteLength": len(binb)}],
          "bufferViews": [{"buffer": 0, "byteOffset": 0, "byteLength": len(pb), "target": 34962},
                          {"buffer": 0, "byteOffset": len(pb), "byteLength": len(ib), "target": 34963}],
          "accessors": [{"bufferView": 0, "componentType": 5126, "count": len(V), "type": "VEC3",
                         "min": V.min(0).tolist(), "max": V.max(0).tolist()},
                        {"bufferView": 1, "componentType": 5125, "count": F.size, "type": "SCALAR"}]}
    jb = json.dumps(js).encode()
    jb += b' ' * (-len(jb) % 4)
    with open(path, 'xb') as f:
        f.write(b'glTF' + struct.pack('<II', 2, 12 + 8 + len(jb) + 8 + len(binb)))
        f.write(struct.pack('<I', len(jb)) + b'JSON' + jb)
        f.write(struct.pack('<I', len(binb)) + b'BIN\0' + binb)
