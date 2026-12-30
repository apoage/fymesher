"""Before/after render sheet for docs/m1 (JPEG <= 300 KB). Orthographic CPU ray casts (open3d), shaded by the
first hit; magenta = a back face seen first (see-through under one-sided drawing), like the project's T210 gate sheet.
python -I sheet_m1.py <out.jpg (new)> <title> <label=path.glb> [<label=path.glb> ...]   (rows = meshes, cols = views)
Frame: the GLBs' own frame (Y up)."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import glb_np  # noqa: E402
import numpy as np  # noqa: E402

VIEWS = (("front", [0, 0, -1]), ("side", [-1, 0, 0]), ("top", [0, -1, 0]), ("3q", [-0.6, -0.5, -0.6]))


def render(scene, cen, R, d, N):
    import open3d as o3d
    d = np.array(d, float)
    d /= np.linalg.norm(d)
    up = np.array([0, 1.0, 0]) if abs(d[1]) < 0.9 else np.array([0, 0, 1.0])
    rt = np.cross(d, up)
    rt /= np.linalg.norm(rt)
    u2 = np.cross(rt, d)
    g = (np.arange(N) + 0.5) / N * 2 - 1
    gx, gy = np.meshgrid(g, -g)
    o = cen - d * 4 * R + (gx.ravel() * R)[:, None] * rt + (gy.ravel() * R)[:, None] * u2
    rays = np.concatenate([o, np.broadcast_to(d, o.shape)], 1).astype(np.float32)
    ans = scene.cast_rays(o3d.core.Tensor(rays))
    pid = ans["primitive_ids"].numpy()
    nrm = ans["primitive_normals"].numpy()
    ok = pid != scene.INVALID_ID
    front = ok & ((nrm @ d) < 0)
    back = ok & ~front
    L = np.array([0.4, 0.75, 0.5])
    L /= np.linalg.norm(L)
    img = np.full((N * N, 3), 255, np.uint8)
    sh = 0.22 + 0.45 * np.clip(-(nrm[front] @ d), 0, 1) + 0.33 * np.clip(nrm[front] @ L, 0, 1)
    img[front] = (sh[:, None] * np.array([205, 205, 210])).astype(np.uint8)
    img[back] = [230, 0, 200]
    return img.reshape(N, N, 3), int(back.sum()), int(ok.sum())


def main():
    import open3d as o3d
    from PIL import Image, ImageDraw
    out, title, items = sys.argv[1], sys.argv[2], [a.split("=", 1) for a in sys.argv[3:]]
    if os.path.exists(out):
        raise SystemExit("exists: " + out)
    N = 260
    meshes = [(lab, *glb_np.load(p)) for lab, p in items]
    lo = np.min([V.min(0) for _, V, _ in meshes], 0)
    hi = np.max([V.max(0) for _, V, _ in meshes], 0)
    cen = (lo + hi) / 2
    R = float(np.linalg.norm(hi - lo) / 2 * 1.02)
    H = 20
    im = Image.new("RGB", (N * len(VIEWS), H + len(meshes) * (N + 16)), "white")
    dr = ImageDraw.Draw(im)
    dr.text((4, 4), title, fill=(0, 0, 0))
    y = H
    for lab, V, F in meshes:
        sc = o3d.t.geometry.RaycastingScene()
        sc.add_triangles(o3d.core.Tensor(V.astype(np.float32)), o3d.core.Tensor(F.astype(np.uint32)))
        for i, (name, d) in enumerate(VIEWS):
            img, nb, nh = render(sc, cen, R, d, N)
            im.paste(Image.fromarray(img), (i * N, y + 16))
            dr.text((i * N + 3, y + 2), "%s %s (%d tris) back-hit %.2f%%" % (lab, name, len(F), 100 * nb / max(1, nh)), fill=(0, 0, 0))
        y += N + 16
    for q in (85, 75, 65, 55, 45):
        im.save(out + ".tmp.jpg", quality=q)
        if os.path.getsize(out + ".tmp.jpg") <= 300_000:
            break
    os.rename(out + ".tmp.jpg", out)
    print(out, os.path.getsize(out))


if __name__ == "__main__":
    main()
