"""FYM-RD1 cheap signals of a SOURCE model (no renderer): where its information lives, for the router question
"is the bit allocation visible from cheap signals?".

- curvature energy: sum over interior edges of (edge length x dihedral angle^2) / sqrt(surface area), after
  welding positions (dimensionless; a flat plane is 0, a sphere approximated by n faces tends to a constant);
  also the share of edges sharper than 30 deg.
- colour energy: mean gradient magnitude of the base-colour luminance (0..1) at 512 px over the texture, and its
  standard deviation (a flat or factor-only colour is 0);
- normal-map energy: mean |xy| of the source's tangent normal map at 512 px (detail already stored as a map).
"""
from __future__ import annotations

import numpy as np

import rate


def curvature_energy(mesh: dict) -> dict:
    P, F = mesh["P"], mesh["F"]
    q = np.round((P - P.min(0)) / max(np.ptp(P, 0).max(), 1e-12) * 2 ** 20).astype(np.int64)
    _, inv = np.unique(q, axis=0, return_inverse=True)
    Fw = inv.ravel()[F]
    fn = np.cross(P[F[:, 1]] - P[F[:, 0]], P[F[:, 2]] - P[F[:, 0]])
    area = 0.5 * np.linalg.norm(fn, axis=1)
    fn = fn / np.maximum(np.linalg.norm(fn, axis=1, keepdims=True), 1e-20)
    e = np.concatenate([Fw[:, [0, 1]], Fw[:, [1, 2]], Fw[:, [2, 0]]])
    fid = np.tile(np.arange(len(F)), 3)
    key = np.sort(e, axis=1)
    order = np.lexsort((key[:, 1], key[:, 0]))
    ks, fs = key[order], fid[order]
    same = np.all(ks[1:] == ks[:-1], axis=1)
    i = np.nonzero(same)[0]
    a, b = fs[i], fs[i + 1]
    ang = np.arccos(np.clip((fn[a] * fn[b]).sum(1), -1.0, 1.0))
    # edge length from welded vertex representatives
    rep = np.zeros(inv.max() + 1, dtype=np.int64)
    rep[inv.ravel()] = np.arange(len(P))
    ln = np.linalg.norm(P[rep[ks[i, 0]]] - P[rep[ks[i, 1]]], axis=1)
    A = float(area.sum())
    return {"curv_energy": round(float((ln * ang ** 2).sum() / max(np.sqrt(A), 1e-12)), 4),
            "sharp30_share": round(float((ang > np.radians(30)).mean()) if len(ang) else 0.0, 4),
            "faces": int(len(F))}


def colour_energy(js: dict, bins: bytes, roles: dict[int, str], load_image, resize_to) -> dict:
    out = {"colour_grad": 0.0, "colour_std": 0.0, "normal_map_xy": 0.0}
    for ii, role in roles.items():
        if role == "basecolor":
            img = resize_to(load_image(js, bins, ii), 512).astype(np.float64) / 255.0
            y = img[:, :, :3] @ np.array([0.2126, 0.7152, 0.0722])
            gx, gy = np.diff(y, axis=1)[:-1, :], np.diff(y, axis=0)[:, :-1]
            out["colour_grad"] = round(float(np.sqrt(gx ** 2 + gy ** 2).mean()), 5)
            out["colour_std"] = round(float(y.std()), 5)
        elif role == "normal":
            img = resize_to(load_image(js, bins, ii), 512).astype(np.float64) / 127.5 - 1.0
            out["normal_map_xy"] = round(float(np.linalg.norm(img[:, :, :2], axis=2).mean()), 5)
    return out


def model_signals(src_glb) -> dict:
    import run_rd

    js, bins = rate.read_glb(src_glb)
    mesh = rate.read_mesh(src_glb)
    s = curvature_energy(mesh)
    s.update(colour_energy(js, bins, run_rd.material_roles(js), run_rd.load_image, run_rd.resize_to))
    return s


# ------------------------------------------------------------------------------------------------ FYM-RD2 additions
F_SCALES = (250, 1000, 4000, 16000)  # the face grid of run_rd.F_GRID
S_SCALES = (128, 256, 512, 1024)  # the map grid of run_rd.S_GRID


def _weld(P: np.ndarray, F: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    q = np.round((P - P.min(0)) / max(np.ptp(P, 0).max(), 1e-12) * 2 ** 20).astype(np.int64)
    _, inv = np.unique(q, axis=0, return_inverse=True)
    return inv.ravel(), inv.ravel()[F]


def components(F_welded: np.ndarray, n: int) -> int:
    """Connected components of the welded face graph (faces sharing a vertex)."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    r = np.repeat(np.arange(len(F_welded)), 3)
    m = coo_matrix((np.ones(len(r)), (r, F_welded.ravel())), shape=(len(F_welded), n)).tocsr()
    k, _ = connected_components(m @ m.T, directed=False)
    return int(k)


def grid_detail_share(X: np.ndarray, V: np.ndarray, w: np.ndarray, scales: dict, total_scale: float) -> dict:
    """Spectrum proxy by box averaging: E(r) = weighted mean |v - mean_cell_r(v)|^2 with cells of side r (a box
    low-pass); the share of the variation at scales finer than r is E(r) / E(total_scale). V = per-sample vectors
    (face normals, or colours), w = weights (areas)."""
    def energy(r: float) -> float:
        key = np.floor((X - X.min(0)) / max(r, 1e-12)).astype(np.int64)
        _, inv = np.unique(key, axis=0, return_inverse=True)
        inv = inv.ravel()
        k = inv.max() + 1
        sw = np.bincount(inv, w, k)
        mean = np.stack([np.bincount(inv, w * V[:, j], k) for j in range(V.shape[1])], 1) / np.maximum(sw, 1e-30)[:, None]
        return float((w * ((V - mean[inv]) ** 2).sum(1)).sum() / max(w.sum(), 1e-30))
    tot = energy(total_scale)
    return {name: (round(energy(r) / tot, 5) if tot > 0 else 0.0) for name, r in scales.items()}


def uv_stretch(P: np.ndarray, F: np.ndarray, UV: np.ndarray | None) -> float:
    """Area-weighted std of log(3D area share / UV area share) over faces with UV area > 0 (0 = every face gets
    texels in proportion to its area); 0.0 for a source without UVs (no texel distribution to measure)."""
    if UV is None:
        return 0.0
    t = P[F]
    a3 = 0.5 * np.linalg.norm(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), axis=1)
    u = UV[F]
    a2 = 0.5 * np.abs((u[:, 1, 0] - u[:, 0, 0]) * (u[:, 2, 1] - u[:, 0, 1]) - (u[:, 2, 0] - u[:, 0, 0]) * (u[:, 1, 1] - u[:, 0, 1]))
    ok = (a3 > 0) & (a2 > 0)
    if ok.sum() < 3:
        return 0.0
    r = np.log((a3[ok] / a3[ok].sum()) / (a2[ok] / a2[ok].sum()))
    w = a3[ok] / a3[ok].sum()
    m = (w * r).sum()
    return round(float(np.sqrt((w * (r - m) ** 2).sum())), 4)


def colour_spectrum(img: np.ndarray) -> dict:
    """Share of the luminance variance a map at side S loses (box down to S, bilinear back up), S in S_SCALES, read
    from the colour map at its own resolution (at most 2048: larger maps are box-halved first)."""
    from PIL import Image

    im = Image.fromarray(img[:, :, :3])
    while max(im.size) > 2048:
        im = im.reduce(2)
    y = np.asarray(im).astype(np.float64) / 255.0 @ np.array([0.2126, 0.7152, 0.0722])
    var = float(y.var())
    out = {}
    for S in S_SCALES:
        if max(y.shape) <= S or var <= 0:
            out[f"colour_lost_S{S}"] = 0.0
            continue
        sc = S / max(y.shape)
        small = Image.fromarray(y.astype(np.float32), "F").resize((max(1, round(y.shape[1] * sc)), max(1, round(y.shape[0] * sc))),
                                                                  Image.Resampling.BOX)
        up = np.asarray(small.resize((y.shape[1], y.shape[0]), Image.Resampling.BILINEAR))
        out[f"colour_lost_S{S}"] = round(float(((y - up) ** 2).mean() / var), 5)
    return out


def model_signals_v2(src_glb, clay: bool = False) -> dict:
    """Every RD2 cheap signal of a source (seconds; no bake, no render)."""
    import run_rd

    js, bins = rate.read_glb(src_glb)
    mesh = rate.read_mesh(src_glb)
    P, F = mesh["P"], mesh["F"]
    s = curvature_energy(mesh)
    roles = run_rd.material_roles(js)
    if clay:
        roles = {k: v for k, v in roles.items() if v == "normal"}
    s.update(colour_energy(js, bins, roles, run_rd.load_image, run_rd.resize_to))
    # a colour map stored as emissive (no base-colour texture) counts as the colour map
    col_img = None
    for want in ("basecolor", "emissive"):
        ii = [k for k, v in roles.items() if v == want]
        if ii:
            col_img = run_rd.load_image(js, bins, ii[0])
            if want == "emissive" and s["colour_std"] == 0.0:
                s.update({k: v for k, v in colour_energy(js, bins, {ii[0]: "basecolor"}, run_rd.load_image,
                                                         run_rd.resize_to).items() if k.startswith("colour")})
            break
    s["has_colour_map"] = int(col_img is not None)
    s["has_normal_map"] = int(any(v == "normal" for v in roles.values()))
    s["has_vertex_colour"] = int(mesh.get("C") is not None and not clay)
    s.update(colour_spectrum(col_img) if col_img is not None else {f"colour_lost_S{S}": 0.0 for S in S_SCALES})
    tri = P[F]
    fnv = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    area = 0.5 * np.linalg.norm(fnv, axis=1)
    A = float(area.sum())
    diag = float(np.linalg.norm(np.ptp(P, 0)))
    s["log10_faces"] = round(float(np.log10(len(F))), 4)
    s["area_bbox"] = round(A / max(diag ** 2, 1e-30), 5)
    inv, Fw = _weld(P, F)
    s["components"] = components(Fw, int(inv.max()) + 1)
    s["src_mesh_kib"] = round(rate.mesh_rate(mesh, uv=mesh.get("UV") is not None and not clay,
                                             color=bool(s["has_vertex_colour"]), draco=False)["gpu_bytes"] / 1024, 2)
    s["uv_stretch"] = uv_stretch(P, F, mesh.get("UV") if not clay else None)
    # curvature spectrum: share of the face-normal variation at scales finer than the edge of an F-face base mesh
    # (equilateral triangles covering the area: l_F = sqrt(4 A / (sqrt(3) F)))
    cen = tri.mean(1)
    fn = fnv / np.maximum(np.linalg.norm(fnv, axis=1, keepdims=True), 1e-30)
    scales = {f"curv_fine_F{f}": float(np.sqrt(4 * A / (np.sqrt(3) * f))) for f in F_SCALES}
    s.update(grid_detail_share(cen, fn, area, scales, diag / 2))
    if s["has_vertex_colour"]:
        C = mesh["C"][:, :3] @ np.array([0.2126, 0.7152, 0.0722])
        cf = C[F].mean(1)[:, None]
        s["colour_std"] = round(float(np.sqrt(np.average((cf[:, 0] - np.average(cf[:, 0], weights=area)) ** 2,
                                                         weights=area))), 5)
        sc = {f"vcol_fine_F{f}": float(np.sqrt(4 * A / (np.sqrt(3) * f))) for f in F_SCALES}
        s.update(grid_detail_share(cen, cf, area, sc, diag / 2))
    return s
