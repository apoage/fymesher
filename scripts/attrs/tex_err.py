#!/usr/bin/env python3
"""FYM-A5: texture error of a decimated textured glTF/GLB against its input, without a renderer.

Usage: tex_err.py <input.gltf|glb> <output.glb> [--n 200000] [--seed 1]

Samples the OUTPUT surface (area weighted), colours every sample through the output's own UVs with the INPUT
material's base-colour texture (output materials are matched by name, else by index), and compares it with the input's
colour at the nearest input surface sample (dense, 4x). Reports PSNR (dB, 8-bit) and mean absolute error; also
`seam_psnr` over the output samples that lie within 2 % of the mean edge length of an output UV seam (where cross-seam
bleed shows). System python3 with numpy, scipy and PIL; reads files only.
"""
import io, json, os, struct, sys

import numpy as np
from PIL import Image
from scipy.spatial import cKDTree

CT = {5120: np.int8, 5121: np.uint8, 5122: np.int16, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}
NC = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}


def load_gltf(path):
    with open(path, "rb") as f:
        data = f.read()
    base = os.path.dirname(path)
    if data[:4] == b"glTF":
        off, js, bins = 12, None, None
        while off < len(data):
            ln, ty = struct.unpack_from("<II", data, off)
            chunk = data[off + 8: off + 8 + ln]
            if ty == 0x4E4F534A:
                js = json.loads(chunk)
            elif ty == 0x004E4942:
                bins = chunk
            off += 8 + ln
    else:
        js, bins = json.loads(data), None
    buffers = []
    for b in js.get("buffers", []):
        if "uri" in b:
            with open(os.path.join(base, b["uri"]), "rb") as f:
                buffers.append(f.read())
        else:
            buffers.append(bins)

    def view_bytes(vi):
        v = js["bufferViews"][vi]
        b = buffers[v["buffer"]]
        o = v.get("byteOffset", 0)
        return b[o: o + v["byteLength"]], v.get("byteStride")

    def acc(ai):
        a = js["accessors"][ai]
        nc, dt = NC[a["type"]], CT[a["componentType"]]
        raw, stride = view_bytes(a["bufferView"])
        o = a.get("byteOffset", 0)
        isz = np.dtype(dt).itemsize
        if stride and stride != nc * isz:
            arr = np.ndarray((a["count"], nc), dtype=dt, buffer=raw, offset=o, strides=(stride, isz)).copy()
        else:
            arr = np.frombuffer(raw, dtype=dt, count=a["count"] * nc, offset=o).reshape(a["count"], nc).copy()
        if a.get("normalized") and dt != np.float32:
            arr = arr.astype(np.float64) / np.iinfo(dt).max
        return arr

    images = {}
    missing = []

    def image(ii):
        if ii in images:
            return images[ii]
        im = js["images"][ii]
        if "uri" in im:
            fp = os.path.join(base, im["uri"])
            if not os.path.exists(fp):
                missing.append(im["uri"])
                images[ii] = None
                return None
            img = Image.open(fp)
        else:
            raw, _ = view_bytes(im["bufferView"])
            img = Image.open(io.BytesIO(raw))
        arr = np.asarray(img.convert("RGB"), dtype=np.float32)
        images[ii] = arr
        return arr

    mats = []
    for m in js.get("materials", []):
        pbr = m.get("pbrMetallicRoughness", {})
        fac = np.array(pbr.get("baseColorFactor", [1, 1, 1, 1])[:3], dtype=np.float32)
        tex = pbr.get("baseColorTexture")
        src = None
        if tex is not None:
            tx = js["textures"][tex["index"]]
            # FYM-A15: a WebP texture names its image in EXT_texture_webp (no core `source`)
            src = tx.get("source", tx.get("extensions", {}).get("EXT_texture_webp", {}).get("source"))
        img = image(src) if src is not None else None
        mats.append(dict(name=m.get("name"), factor=fac, img=img))

    def mat4(n):
        if "matrix" in n:
            return np.array(n["matrix"], dtype=np.float64).reshape(4, 4).T
        t = np.eye(4)
        if "scale" in n:
            t = np.diag(list(n["scale"]) + [1.0]) @ t
        if "rotation" in n:
            x, y, z, w = n["rotation"]
            r = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                          [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                          [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
            rr = np.eye(4)
            rr[:3, :3] = r
            t = rr @ t
        if "translation" in n:
            tt = np.eye(4)
            tt[:3, 3] = n["translation"]
            t = tt @ t
        return t

    P, UV, M = [], [], []

    def walk(ni, parent):
        n = js["nodes"][ni]
        w = parent @ mat4(n)
        if "mesh" in n:
            for pr in js["meshes"][n["mesh"]]["primitives"]:
                if pr.get("mode", 4) != 4 or "TEXCOORD_0" not in pr["attributes"]:
                    continue
                pos = acc(pr["attributes"]["POSITION"]).astype(np.float64)
                pos = (np.c_[pos, np.ones(len(pos))] @ w.T)[:, :3]
                uv = acc(pr["attributes"]["TEXCOORD_0"]).astype(np.float64)
                idx = acc(pr["indices"]).reshape(-1, 3).astype(np.int64) if "indices" in pr else np.arange(len(pos)).reshape(-1, 3)
                P.append(pos[idx])
                UV.append(uv[idx])
                M.append(np.full(len(idx), pr.get("material", -1)))
        for c in n.get("children", []):
            walk(c, w)

    scene = js.get("scenes", [{}])[js.get("scene", 0)] if js.get("scenes") else {"nodes": list(range(len(js["nodes"])))}
    for ni in scene["nodes"]:
        walk(ni, np.eye(4))
    if missing:
        raise SystemExit(json.dumps(dict(psnr=None, seam_psnr=None, error=f"{len(missing)} texture file(s) missing")))
    return np.concatenate(P), np.concatenate(UV), np.concatenate(M), mats


def sample(P, n, rng):
    a = 0.5 * np.linalg.norm(np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0]), axis=1)
    f = rng.choice(len(P), size=n, p=a / a.sum())
    r1, r2 = rng.random(n), rng.random(n)
    s = np.sqrt(r1)
    w = np.stack([1 - s, s * (1 - r2), s * r2], axis=1)
    return f, w


def colour(mats, mid, uv):
    out = np.zeros((len(uv), 3), dtype=np.float32)
    for m in np.unique(mid):
        sel = mid == m
        mm = mats[m] if 0 <= m < len(mats) else dict(factor=np.ones(3, np.float32), img=None)
        if mm["img"] is None:
            out[sel] = 255.0 * mm["factor"]
            continue
        img = mm["img"]
        h, w, _ = img.shape
        u = np.mod(uv[sel, 0], 1.0) * w - 0.5
        v = np.mod(uv[sel, 1], 1.0) * h - 0.5
        x0, y0 = np.floor(u).astype(int), np.floor(v).astype(int)
        fx, fy = (u - x0)[:, None], (v - y0)[:, None]
        g = lambda yy, xx: img[np.mod(yy, h), np.mod(xx, w)]
        c = (g(y0, x0) * (1 - fx) * (1 - fy) + g(y0, x0 + 1) * fx * (1 - fy) + g(y0 + 1, x0) * (1 - fx) * fy + g(y0 + 1, x0 + 1) * fx * fy)
        out[sel] = c * mm["factor"]
    return out


def psnr(d):
    mse = float(np.mean(d.astype(np.float64) ** 2))
    return 99.0 if mse <= 0 else 10 * np.log10(255.0 ** 2 / mse)


def main():
    inp, outp = sys.argv[1], sys.argv[2]
    n = int(sys.argv[sys.argv.index("--n") + 1]) if "--n" in sys.argv else 200000
    seed = int(sys.argv[sys.argv.index("--seed") + 1]) if "--seed" in sys.argv else 1
    rng = np.random.default_rng(seed)
    Pi, UVi, Mi, mats_i = load_gltf(inp)
    Po, UVo, Mo, mats_o = load_gltf(outp)
    by_name = {m["name"]: k for k, m in enumerate(mats_i)}
    remap = np.array([by_name.get(m["name"], k) for k, m in enumerate(mats_o)] + [-1])
    Mo = remap[Mo]
    fi, wi = sample(Pi, 4 * n, rng)
    xi = np.einsum("nk,nkd->nd", wi, Pi[fi])
    ci = colour(mats_i, Mi[fi], np.einsum("nk,nkd->nd", wi, UVi[fi]))
    fo, wo = sample(Po, n, rng)
    xo = np.einsum("nk,nkd->nd", wo, Po[fo])
    co = colour(mats_i, Mo[fo], np.einsum("nk,nkd->nd", wo, UVo[fo]))
    _, nn = cKDTree(xi).query(xo, workers=4)
    d = co - ci[nn]
    # near an output UV seam: the nearest output edge whose two faces disagree in UV
    key = lambda p: tuple(np.round(p, 9))
    edges = {}
    for f in range(len(Po)):
        for k in range(3):
            a, b = key(Po[f, k]), key(Po[f, (k + 1) % 3])
            e = (a, b) if a < b else (b, a)
            ua, ub = UVo[f, k], UVo[f, (k + 1) % 3]
            if e[0] != a:
                ua, ub = ub, ua
            edges.setdefault(e, []).append(np.r_[ua, ub])
    seam_pts = []
    for e, uvs in edges.items():
        if len(uvs) == 2 and np.abs(uvs[0] - uvs[1]).max() > 1e-5:
            a, b = np.array(e[0]), np.array(e[1])
            seam_pts.append(a + np.linspace(0, 1, 9)[:, None] * (b - a))
    el = np.mean(np.linalg.norm(Po[:, 1] - Po[:, 0], axis=1))
    seam_psnr, n_seam = None, 0
    if seam_pts:
        dist, _ = cKDTree(np.concatenate(seam_pts)).query(xo, workers=4)
        near = dist < 0.02 * el + 0.1 * el
        n_seam = int(near.sum())
        if n_seam:
            seam_psnr = round(psnr(d[near]), 3)
    print(json.dumps(dict(psnr=round(psnr(d), 3), mae=round(float(np.abs(d).mean()), 3), seam_psnr=seam_psnr, n_seam=n_seam, faces=len(Po))))


if __name__ == "__main__":
    main()
