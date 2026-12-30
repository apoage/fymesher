#!/usr/bin/env python3
"""FYM-SK1: pose a skinned glTF / GLB with linear blend skinning (numpy only, no Blender).

posed(v) = sum_i w_i * (G(joint_i) @ IBM_i) @ v for every primitive of a node with a skin (glTF 2.0 3.7.3: the
skinned mesh node's own transform is ignored); world(node) @ v for a node without a skin. Animations are sampled at
time t (LINEAR / STEP / CUBICSPLINE; rotations slerp'd), or the rest pose is used, or a synthetic pose bends the
largest joints (by skinned weight) by an angle.

Subcommands (one JSON line on stdout each):
  check  IN OUT [--times t1,t2,..]   round trip: OUT's posed mesh vs IN's posed mesh at the given times (vertex
                                     correspondence by rest position), weight sums, joint index range
  export MESH OUTDIR [--times ..] [--bend N --deg D --ref REF]
                                     write MESH posed at each time (or each synthetic pose) as OBJ
  info   MESH                        animations, durations, joints, influence statistics
"""
import argparse
import json
import math
import os
import struct
import sys

import numpy as np

COMP = {5120: np.int8, 5121: np.uint8, 5122: np.int16, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}
NCOMP = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT2": 4, "MAT3": 9, "MAT4": 16}


def read_glb(path):
    b = open(path, "rb").read()
    if b[:4] != b"glTF":
        raise SystemExit(f"{path}: not a GLB")
    n = struct.unpack_from("<I", b, 12)[0]
    j = json.loads(b[20:20 + n])
    off = 20 + n
    binc = b""
    if off < len(b):
        ln = struct.unpack_from("<I", b, off)[0]
        binc = b[off + 8:off + 8 + ln]
    return j, binc


def accessor(j, binc, i):
    a = j["accessors"][i]
    dt = np.dtype(COMP[a["componentType"]]).newbyteorder("<")
    nc = NCOMP[a["type"]]
    cnt = a["count"]
    if "sparse" in a:
        raise SystemExit("sparse accessors are not supported by this script")
    if "bufferView" not in a:
        out = np.zeros((cnt, nc), dt)
    else:
        v = j["bufferViews"][a["bufferView"]]
        if v.get("buffer", 0) != 0:
            raise SystemExit("only the GLB BIN buffer is supported")
        start = v.get("byteOffset", 0) + a.get("byteOffset", 0)
        es = dt.itemsize * nc
        stride = v.get("byteStride", es)
        raw = np.frombuffer(binc, np.uint8)
        idx = start + np.arange(cnt)[:, None] * stride + np.arange(es)[None, :]
        out = raw[idx].copy().view(dt).reshape(cnt, nc)
    out = out.astype(np.float64)
    if a.get("normalized"):
        if dt == np.uint8:
            out /= 255.0
        elif dt == np.uint16:
            out /= 65535.0
        elif dt == np.int8:
            out = np.maximum(out / 127.0, -1.0)
        elif dt == np.int16:
            out = np.maximum(out / 32767.0, -1.0)
    return out


def quat_mat(q):
    x, y, z, w = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def trs(t, r, s):
    m = np.eye(4)
    m[:3, :3] = quat_mat(r) @ np.diag(s)
    m[:3, 3] = t
    return m


def slerp(a, b, u):
    a = a / np.linalg.norm(a)
    b = b / np.linalg.norm(b)
    d = float(np.dot(a, b))
    if d < 0:
        b, d = -b, -d
    if d > 0.9995:
        q = a + u * (b - a)
        return q / np.linalg.norm(q)
    th = math.acos(min(1.0, d))
    return (math.sin((1 - u) * th) * a + math.sin(u * th) * b) / math.sin(th)


class Scene:
    def __init__(self, path):
        self.path = path
        self.j, self.bin = read_glb(path)
        j = self.j
        self.nodes = j.get("nodes", [])
        self.parent = [None] * len(self.nodes)
        for i, n in enumerate(self.nodes):
            for c in n.get("children", []):
                self.parent[c] = i
        self.rest = []
        for n in self.nodes:
            if "matrix" in n:
                self.rest.append(("m", np.array(n["matrix"], float).reshape(4, 4).T))
            else:
                self.rest.append(("trs", np.array(n.get("translation", [0, 0, 0]), float),
                                  np.array(n.get("rotation", [0, 0, 0, 1]), float),
                                  np.array(n.get("scale", [1, 1, 1]), float)))

    def anim_duration(self, ai=0):
        a = self.j.get("animations", [])[ai]
        return max(float(accessor(self.j, self.bin, s["input"]).max()) for s in a["samplers"])

    def sample(self, ai, t):
        """{node: (path, value)} of animation ai at time t."""
        out = {}
        if ai >= len(self.j.get("animations", [])):
            return out  # no animation: rest pose (a check then reports the difference)
        a = self.j["animations"][ai]
        for ch in a["channels"]:
            s = a["samplers"][ch["sampler"]]
            tin = accessor(self.j, self.bin, s["input"])[:, 0]
            vout = accessor(self.j, self.bin, s["output"])
            interp = s.get("interpolation", "LINEAR")
            path = ch["target"]["path"]
            if interp == "CUBICSPLINE":
                vout = vout.reshape(len(tin), 3, -1)
            k = int(np.searchsorted(tin, t, side="right") - 1)
            if k < 0 or len(tin) == 1:
                v = vout[0][1] if interp == "CUBICSPLINE" else vout[0]
            elif k >= len(tin) - 1:
                v = vout[-1][1] if interp == "CUBICSPLINE" else vout[-1]
            else:
                t0, t1 = tin[k], tin[k + 1]
                u = (t - t0) / (t1 - t0)
                if interp == "STEP":
                    v = vout[k]
                elif interp == "CUBICSPLINE":
                    dt = t1 - t0
                    p0, m0 = vout[k][1], vout[k][2] * dt
                    p1, m1 = vout[k + 1][1], vout[k + 1][0] * dt
                    u2, u3 = u * u, u * u * u
                    v = (2 * u3 - 3 * u2 + 1) * p0 + (u3 - 2 * u2 + u) * m0 + (-2 * u3 + 3 * u2) * p1 + (u3 - u2) * m1
                    if path == "rotation":
                        v = v / np.linalg.norm(v)
                elif path == "rotation":
                    v = slerp(vout[k], vout[k + 1], u)
                else:
                    v = vout[k] + u * (vout[k + 1] - vout[k])
            out.setdefault(ch["target"]["node"], {})[path] = np.asarray(v, float)
        return out

    def world(self, anim=None, extra=None):
        """World matrices; anim = {node: {path: value}}, extra = {node: 4x4 post-multiplied local rotation}."""
        loc = []
        for i, r in enumerate(self.rest):
            ov = (anim or {}).get(i, {})
            if r[0] == "m":
                m = r[1].copy()
                if ov:
                    raise SystemExit("animated node with a matrix")
            else:
                m = trs(ov.get("translation", r[1]), ov.get("rotation", r[2]), ov.get("scale", r[3]))
            if extra and i in extra:
                m = m @ extra[i]
            loc.append(m)
        g = [None] * len(self.nodes)

        def get(i):
            if g[i] is None:
                p = self.parent[i]
                g[i] = loc[i] if p is None else get(p) @ loc[i]
            return g[i]

        import sys as _s
        _s.setrecursionlimit(10000)
        for i in range(len(self.nodes)):
            get(i)
        return g

    def mesh_nodes(self):
        sc = self.j.get("scene", 0)
        roots = self.j["scenes"][sc]["nodes"] if self.j.get("scenes") else []
        out, stack = [], list(reversed(roots))
        while stack:
            i = stack.pop()
            if "mesh" in self.nodes[i]:
                out.append(i)
            stack.extend(reversed(self.nodes[i].get("children", [])))
        return out

    def prims(self):
        """[(node, rest positions (baked world for unskinned / mesh-local for skinned), joints, weights, tris)]"""
        res = []
        for ni in self.mesh_nodes():
            n = self.nodes[ni]
            for p in self.j["meshes"][n["mesh"]]["primitives"]:
                if p.get("mode", 4) != 4:
                    continue
                pos = accessor(self.j, self.bin, p["attributes"]["POSITION"])
                if "indices" in p:
                    tri = accessor(self.j, self.bin, p["indices"])[:, 0].astype(np.int64)
                else:
                    tri = np.arange(len(pos))
                tri = tri[:len(tri) // 3 * 3].reshape(-1, 3)
                js, ws = [], []
                k = 0
                while f"JOINTS_{k}" in p["attributes"] and f"WEIGHTS_{k}" in p["attributes"]:
                    js.append(accessor(self.j, self.bin, p["attributes"][f"JOINTS_{k}"]).astype(np.int64))
                    ws.append(accessor(self.j, self.bin, p["attributes"][f"WEIGHTS_{k}"]))
                    k += 1
                J = np.concatenate(js, 1) if js else None
                W = np.concatenate(ws, 1) if ws else None
                res.append((ni, pos, J, W, tri))
        return res

    def skin_mats(self, si, g):
        sk = self.j["skins"][si]
        nj = len(sk["joints"])
        if "inverseBindMatrices" in sk:
            ibm = accessor(self.j, self.bin, sk["inverseBindMatrices"]).reshape(nj, 4, 4).transpose(0, 2, 1)
        else:
            ibm = np.tile(np.eye(4), (nj, 1, 1))
        return np.stack([g[jn] @ ibm[k] for k, jn in enumerate(sk["joints"])])

    def rest_world(self):
        """Rest positions as the fymesher loader bakes them (node world @ v), concatenated, and the faces."""
        g = self.world()
        P, T, off = [], [], 0
        for ni, pos, J, W, tri in self.prims():
            h = np.c_[pos, np.ones(len(pos))]
            P.append((h @ g[ni].T)[:, :3])
            T.append(tri + off)
            off += len(pos)
        return np.concatenate(P), np.concatenate(T)

    def posed(self, anim=None, extra=None):
        g = self.world(anim, extra)
        P, T, off = [], [], 0
        for ni, pos, J, W, tri in self.prims():
            h = np.c_[pos, np.ones(len(pos))]
            if "skin" in self.nodes[ni] and J is not None:
                M = self.skin_mats(self.nodes[ni]["skin"], g)  # nj x 4 x 4
                blend = np.einsum("vk,vkab->vab", W, M[J])
                P.append(np.einsum("vab,vb->va", blend, h)[:, :3])
            else:
                P.append((h @ g[ni].T)[:, :3])
            T.append(tri + off)
            off += len(pos)
        return np.concatenate(P), np.concatenate(T)

    def influences(self):
        out = []
        for ni, pos, J, W, tri in self.prims():
            if J is not None:
                out.append((J, W, len(self.j["skins"][self.nodes[ni]["skin"]]["joints"]) if "skin" in self.nodes[ni] else None))
        return out


def times_of(sc, spec, n=3):
    if spec:
        return [float(x) for x in spec.split(",")]
    if not sc.j.get("animations"):
        return []
    d = sc.anim_duration(0)
    return [d * (k + 1) / (n + 1) for k in range(n)]


def bend_poses(sc, n_joints, deg, n_poses):
    """Synthetic poses: the `n_joints` joints with the largest summed weight, bent about their local x / z axis."""
    if not sc.j.get("skins"):
        return []
    tot = {}
    sk = sc.j["skins"][0]
    for J, W, nj in sc.influences():
        for k in range(J.shape[1]):
            for jj, ww in zip(J[:, k], W[:, k]):
                tot[int(jj)] = tot.get(int(jj), 0.0) + float(ww)
    top = [sk["joints"][j] for j, _ in sorted(tot.items(), key=lambda x: -x[1])[:n_joints]]
    poses = []
    for p in range(n_poses):
        ax = [np.array([1.0, 0, 0]), np.array([0, 0, 1.0]), np.array([0, 1.0, 0])][p % 3]
        sgn = 1 if p % 2 == 0 else -1
        a = math.radians(deg) * sgn
        q = np.r_[ax * math.sin(a / 2), math.cos(a / 2)]
        R = np.eye(4)
        R[:3, :3] = quat_mat(q)
        poses.append({n: R for n in top})
    return poses


def write_obj(path, P, T):
    with open(path, "w") as f:
        for p in P:
            f.write(f"v {p[0]:.9g} {p[1]:.9g} {p[2]:.9g}\n")
        for t in T:
            f.write(f"f {t[0] + 1} {t[1] + 1} {t[2] + 1}\n")


def cmd_check(a):
    si, so = Scene(a.input), Scene(a.output)
    ts = times_of(si, a.times)
    ri, _ = si.rest_world()
    ro, _ = so.rest_world()
    lo, hi = ri.min(0), ri.max(0)
    diag = float(np.linalg.norm(hi - lo))
    from scipy.spatial import cKDTree
    tree = cKDTree(ri)
    cand = tree.query_ball_point(ro, r=max(1e-6 * diag, 1e-9))
    unmatched = sum(1 for c in cand if not c)
    res = {"input": os.path.basename(a.input), "output": os.path.basename(a.output), "diag": diag, "times": ts,
           "unmatched_rest_vertices": unmatched, "max_err_rel": {}}
    poses = [("rest", None)] + [(f"t={t:.4g}", t) for t in ts]
    for name, t in poses:
        pi, _ = si.posed(None if t is None else si.sample(0, t))
        po, _ = so.posed(None if t is None else so.sample(0, t))
        err = 0.0
        for k, c in enumerate(cand):
            if c:
                err = max(err, float(np.min(np.linalg.norm(pi[c] - po[k], axis=1))))
        res["max_err_rel"][name] = err / diag
    sums, oob, nonsorted = [], 0, 0
    for J, W, nj in so.influences():
        sums.append(np.abs(W.sum(1) - 1.0).max())
        if nj is not None:
            oob += int(((J >= nj) & (W > 0)).sum())
    res["max_weight_sum_dev"] = float(max(sums)) if sums else None
    res["joint_index_out_of_range"] = oob
    res["skins_out"] = len(so.j.get("skins", []))
    res["animations_in_out"] = [len(si.j.get("animations", [])), len(so.j.get("animations", []))]
    ok = (unmatched == 0 and all(v <= a.tol for v in res["max_err_rel"].values()) and res["max_weight_sum_dev"] is not None
          and res["max_weight_sum_dev"] <= 1e-6 and oob == 0)
    res["ok"] = bool(ok)
    print(json.dumps(res))
    return 0 if ok else 1


def cmd_export(a):
    sc = Scene(a.mesh)
    os.makedirs(a.outdir, exist_ok=True)
    ref = Scene(a.ref) if a.ref else sc
    written = []
    P, T = sc.posed(None)
    write_obj(os.path.join(a.outdir, "rest.obj"), P, T)
    written.append("rest.obj")
    if a.bend:
        for k, pose in enumerate(bend_poses(ref, a.bend, a.deg, a.n)):
            # the pose names nodes of `ref`; outputs keep node indices (attrs::skin), so the same dict applies
            P, T = sc.posed(None, pose)
            name = f"bend{k}.obj"
            write_obj(os.path.join(a.outdir, name), P, T)
            written.append(name)
    else:
        for k, t in enumerate(times_of(ref, a.times, a.n)):
            P, T = sc.posed(sc.sample(0, t))
            name = f"t{k}.obj"
            write_obj(os.path.join(a.outdir, name), P, T)
            written.append(name)
    print(json.dumps({"mesh": os.path.basename(a.mesh), "written": written}))
    return 0


def cmd_info(a):
    sc = Scene(a.mesh)
    infl = sc.influences()
    print(json.dumps({
        "mesh": os.path.basename(a.mesh),
        "animations": [(an.get("name"), sc.anim_duration(i)) for i, an in enumerate(sc.j.get("animations", []))],
        "skins": [len(s["joints"]) for s in sc.j.get("skins", [])],
        "influence_sets": [J.shape[1] // 4 for J, W, nj in infl],
        "vertices": int(sum(len(J) for J, W, nj in infl)),
    }))
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("check")
    c.add_argument("input")
    c.add_argument("output")
    c.add_argument("--times", default="")
    c.add_argument("--tol", type=float, default=1e-5, help="max posed error relative to the bbox diagonal")
    e = sub.add_parser("export")
    e.add_argument("mesh")
    e.add_argument("outdir")
    e.add_argument("--times", default="")
    e.add_argument("--n", type=int, default=5)
    e.add_argument("--bend", type=int, default=0, help="bend the N most-weighted joints instead of sampling the animation")
    e.add_argument("--deg", type=float, default=60.0)
    e.add_argument("--ref", default="", help="pick times / joints from this file (the original) instead of MESH")
    i = sub.add_parser("info")
    i.add_argument("mesh")
    a = ap.parse_args()
    return {"check": cmd_check, "export": cmd_export, "info": cmd_info}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
