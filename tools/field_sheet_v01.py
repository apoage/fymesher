"""Cross-field picture for docs/m2 (JPEG <= 300 KB): orthographic CPU ray casts (open3d), the mesh shaded grey,
streamlines of both cross families traced on the surface (blue / orange), feature edges (red), singularities
(+1/4 green, -1/4 magenta, others yellow). Overlays are depth-tested against the ray-cast surface.
python -I field_sheet_v01.py <out.jpg (new)> <title> <mesh.glb> <field dir (fymesher field -o)> [n_seeds] [views]
views: comma list of view names from VIEWS (default: 3q,front,top,3qlow). Frame: the GLB's own (Y up).
Streamlines (own code): from area-sampled seed points (numpy rng seed 0), each family is traced both ways; in each
face the cross direction closest to the incoming direction is followed to the exit edge, then into the neighbour;
a trace stops after 0.25 x diagonal, at a boundary, or where the direction turns by more than 50 degrees in one face
(next to a singularity)."""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import glb_np  # noqa: E402

VIEWS = {"front": [0, 0, -1], "side": [-1, 0, 0], "top": [0, -1, 0.0001], "3q": [-0.6, -0.55, -0.6],
         "3qlow": [0.6, 0.35, -0.6], "back3q": [0.6, -0.55, 0.6]}


def face_adjacency(F):
    nf = len(F)
    e = np.stack([F, np.roll(F, -1, 1)], 2).reshape(-1, 2)  # face f edge k: F[f,k] -> F[f,k+1]
    key = {}
    for i, (a, b) in enumerate(e.tolist()):
        key[(a, b)] = i
    adj = np.full(nf * 3, -1, np.int64)
    for i, (a, b) in enumerate(e.tolist()):
        j = key.get((b, a))
        if j is not None:
            adj[i] = j // 3
    return adj.reshape(nf, 3)


def trace(V, F, N, D, adj, f0, p0, w0, max_len, max_steps=2000):
    pts = [p0]
    f, p, w = f0, p0, w0
    length = 0.0
    for _ in range(max_steps):
        n = N[f]
        d = D[f]
        c = [d, -d, np.cross(n, d), -np.cross(n, d)]
        dots = [float(x @ w) for x in c]
        k = int(np.argmax(dots))
        if dots[k] < np.cos(np.radians(50)) and len(pts) > 1:
            break
        dirv = c[k]
        tri = V[F[f]]
        # exit: smallest positive t where p + t dir crosses an edge line (in the face plane)
        best_t, best_e = np.inf, -1
        for e in range(3):
            a, b = tri[e], tri[(e + 1) % 3]
            ed = b - a
            en = np.cross(n, ed)  # inward-pointing edge normal for CCW faces
            den = dirv @ en
            if den >= -1e-15:
                continue
            t = ((a - p) @ en) / den
            if t > 1e-12 and t < best_t:
                best_t, best_e = t, e
        # a point a hair outside the face (round-off) can give a far exit: never step further than the face's size
        if best_e < 0 or not np.isfinite(best_t) or best_t > 1.01 * np.linalg.norm(tri.max(0) - tri.min(0)):
            break
        p = p + best_t * dirv
        length += best_t
        pts.append(p)
        if length > max_len:
            break
        g = adj[f, best_e]
        if g < 0:
            break
        w = dirv
        f = g
    return np.array(pts)


def streamlines(V, F, D, n_seeds, diag):
    N = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    A = np.linalg.norm(N, axis=1)
    N = N / np.maximum(A, 1e-300)[:, None]
    adj = face_adjacency(F)
    rng = np.random.default_rng(0)
    seeds = rng.choice(len(F), n_seeds, p=A / A.sum())
    lines = []
    for s in seeds:
        r1, r2 = rng.random(), rng.random()
        q = np.sqrt(r1)
        a, b, c = V[F[s]]
        p0 = (1 - q) * a + q * (1 - r2) * b + q * r2 * c
        for fam, w0 in enumerate([D[s], np.cross(N[s], D[s])]):
            fw = trace(V, F, N, D, adj, s, p0, w0, 0.25 * diag)
            bw = trace(V, F, N, D, adj, s, p0, -w0, 0.25 * diag)
            lines.append((fam, np.concatenate([bw[::-1], fw[1:]])))
    return lines


def main():
    import open3d as o3d
    from PIL import Image, ImageDraw
    out, title, mesh, fdir = sys.argv[1:5]
    n_seeds = int(sys.argv[5]) if len(sys.argv) > 5 else 300
    views = (sys.argv[6] if len(sys.argv) > 6 else "3q,front,top,3qlow").split(",")
    if os.path.exists(out):
        raise SystemExit("exists: " + out)
    V, F = glb_np.load(mesh)
    D = np.fromfile(os.path.join(fdir, "field_dirs.f32"), np.float32).reshape(-1, 3).astype(np.float64)
    assert len(D) == len(F), (len(D), len(F))
    E = np.array(json.load(open(os.path.join(fdir, "features.json")))["edges"], np.int64).reshape(-1, 2)
    S = json.load(open(os.path.join(fdir, "singularities.json")))["singularities"]
    rep = json.load(open(os.path.join(fdir, "field_report.json")))["report"]
    lo, hi = V.min(0), V.max(0)
    cen = (lo + hi) / 2
    diag = float(np.linalg.norm(hi - lo))
    R = diag / 2 * 1.02
    lines = streamlines(V, F, D, n_seeds, diag)
    sc = o3d.t.geometry.RaycastingScene()
    sc.add_triangles(o3d.core.Tensor(V.astype(np.float32)), o3d.core.Tensor(F.astype(np.uint32)))
    Npx = 520
    Hh = 34
    im = Image.new("RGB", (Npx * len(views), Hh + Npx), "white")
    dr = ImageDraw.Draw(im)
    npos = sum(1 for s in S if s["index4"] > 0)
    dr.text((4, 2), title, fill=(0, 0, 0))
    dr.text((4, 17), "%d faces | singularities %d (+%d / -%d), Euler min %d | crease faces: raw mean %.2f / p95 %.2f deg, chord mean %.2f / p95 %.2f deg | "
            "blue/orange = cross families, red = features, green/magenta = +1/4 / -1/4"
            % (len(F), len(S), npos, len(S) - npos, rep["euler_min_singularities"], rep["align_raw"]["mean_deg"], rep["align_raw"]["p95_deg"],
               rep["align_chord"]["mean_deg"], rep["align_chord"]["p95_deg"]), fill=(0, 0, 0))
    for i, vn in enumerate(views):
        d = np.array(VIEWS[vn], float)
        d /= np.linalg.norm(d)
        up = np.array([0, 1.0, 0]) if abs(d[1]) < 0.9 else np.array([0, 0, 1.0])
        rt = np.cross(d, up)
        rt /= np.linalg.norm(rt)
        u2 = np.cross(rt, d)
        g = (np.arange(Npx) + 0.5) / Npx * 2 - 1
        gx, gy = np.meshgrid(g, -g)
        o = cen - d * 4 * R + (gx.ravel() * R)[:, None] * rt + (gy.ravel() * R)[:, None] * u2
        rays = np.concatenate([o, np.broadcast_to(d, o.shape)], 1).astype(np.float32)
        ans = sc.cast_rays(o3d.core.Tensor(rays))
        th = ans["t_hit"].numpy().reshape(Npx, Npx)
        nrm = ans["primitive_normals"].numpy()
        ok = np.isfinite(th.ravel())
        L = np.array([0.4, 0.75, 0.5])
        L /= np.linalg.norm(L)
        img = np.full((Npx * Npx, 3), 255.0)
        sh = 0.30 + 0.40 * np.clip(np.abs(nrm[ok] @ d), 0, 1) + 0.25 * np.clip(nrm[ok] @ L, 0, 1)
        img[ok] = sh[:, None] * np.array([215, 215, 220])
        img = img.reshape(Npx, Npx, 3)

        def proj(P):
            q = P - (cen - d * 4 * R)
            x = (q @ rt) / R
            y = (q @ u2) / R
            t = q @ d
            px = (x + 1) / 2 * Npx - 0.5
            py = (1 - y) / 2 * Npx - 0.5
            return px, py, t

        def visible(P, tol):
            px, py, t = proj(P)
            ix, iy = np.round(px).astype(int), np.round(py).astype(int)
            inb = (ix >= 0) & (ix < Npx) & (iy >= 0) & (iy < Npx)
            vis = np.zeros(len(P), bool)
            vis[inb] = t[inb] <= th[iy[inb], ix[inb]] + tol
            return px, py, vis

        tol = 0.004 * diag
        pil = Image.fromarray(img.astype(np.uint8))
        dd = ImageDraw.Draw(pil)
        cols = [(40, 90, 230), (240, 140, 20)]
        for fam, P in lines:
            if len(P) < 2:
                continue
            px, py, vis = visible(P, tol)
            for k in range(len(P) - 1):
                if vis[k] and vis[k + 1]:
                    dd.line([(px[k], py[k]), (px[k + 1], py[k + 1])], fill=cols[fam], width=1)
        if len(E):
            A, B = V[E[:, 0]], V[E[:, 1]]
            M = (A + B) / 2
            _, _, vm = visible(M, tol)
            pa, qa, _ = proj(A)
            pb, qb, _ = proj(B)
            for k in np.nonzero(vm)[0]:
                dd.line([(pa[k], qa[k]), (pb[k], qb[k])], fill=(220, 20, 20), width=1)
        if S:
            P = np.array([s["position"] for s in S])
            px, py, vis = visible(P, 2 * tol)
            for s, x, y, v in zip(S, px, py, vis):
                if not v:
                    continue
                c = (0, 170, 0) if s["index4"] == 1 else (220, 0, 220) if s["index4"] == -1 else (230, 200, 0)
                dd.ellipse([x - 4, y - 4, x + 4, y + 4], fill=c, outline=(0, 0, 0))
        im.paste(pil, (i * Npx, Hh))
        dr.text((i * Npx + 4, Hh + 2), vn, fill=(0, 0, 0))
    for q in (88, 80, 72, 64, 56, 48):
        im.save(out + ".tmp.jpg", quality=q)
        if os.path.getsize(out + ".tmp.jpg") <= 300_000:
            break
    os.rename(out + ".tmp.jpg", out)
    print(out, os.path.getsize(out), "streamlines", len(lines))


if __name__ == "__main__":
    main()
