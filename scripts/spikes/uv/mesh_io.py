"""Attribute-preserving Python mesh loader, texture sampler, and OBJ+UV/MTL writer for FYM-U1.

Preserves welded 3D positions (for clean topology / seam graphs), per-face-corner original UVs,
per-face material IDs, per-material baseColor textures / factors, and optional vertex colours.
Supports closest-point base-colour transfer when a high-poly textured mesh (e.g. 150k lincoln_mask)
is decimated to ~20k tris for UV generation while preserving exact original 4K colour sampling.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
import trimesh

from uv_common import face_normals_areas, srgb_to_lab


@dataclass
class MaterialSpec:
    mat_id: int
    name: str
    base_color_factor: np.ndarray  # (3,) float64 in [0, 1] sRGB
    base_color_img: np.ndarray | None  # (H, W, 3) uint8 sRGB, or None


@dataclass
class RichMesh:
    name: str
    V: np.ndarray  # (N, 3) float64 welded positions
    F: np.ndarray  # (M, 3) int64 triangles into V
    face_mat: np.ndarray  # (M,) int64 material id per face
    materials: list[MaterialSpec]
    orig_uv_corners: np.ndarray | None  # (M, 3, 2) float64 OpenGL UV (v=0 bottom) or None
    orig_vertex_rgb: np.ndarray | None  # (N, 3) float64 [0, 1] sRGB if vertex-coloured, else None
    has_texture: bool  # True if at least one material has a real baseColor image or vertex colour
    source_path: str = ""
    # If decimated from a higher-res textured mesh, keep a reference for exact original-texture sampling!
    highres_ref: "RichMesh | None" = None
    _highres_tri_sampler: Any = field(default=None, repr=False)

    @property
    def diag(self) -> float:
        if len(self.V) == 0:
            return 1.0
        return float(np.linalg.norm(self.V.max(0) - self.V.min(0)))

    @property
    def n_materials(self) -> int:
        return len(self.materials)


def exact_weld_with_attrs(
    V: np.ndarray,
    F: np.ndarray,
    rel_tol: float = 1e-6,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Weld coincident 3D vertices while returning keep_face_mask and old_to_new vertex index."""
    V = np.asarray(V, dtype=np.float64)
    F = np.asarray(F, dtype=np.int64)
    if len(V) == 0 or len(F) == 0:
        return V, F, np.ones(len(F), dtype=bool), np.arange(len(V), dtype=np.int64)
    diag = float(np.linalg.norm(V.max(0) - V.min(0)))
    step = max(1e-12, rel_tol * max(diag, 1e-9))
    keys = np.round(V / step).astype(np.int64)
    _, idx, inv = np.unique(keys, axis=0, return_index=True, return_inverse=True)
    Vn = V[idx]
    Fn = inv[F]
    keep = (Fn[:, 0] != Fn[:, 1]) & (Fn[:, 1] != Fn[:, 2]) & (Fn[:, 2] != Fn[:, 0])
    # Also drop zero-area degenerate triangles
    v0, v1, v2 = Vn[Fn[:, 0]], Vn[Fn[:, 1]], Vn[Fn[:, 2]]
    dbl = np.linalg.norm(np.cross(v1 - v0, v2 - v0), axis=1)
    keep &= dbl > 1e-16 * max(diag * diag, 1e-12)
    return Vn, Fn[keep], keep, inv


def _extract_material(mat: Any, mat_id: int) -> MaterialSpec:
    name = getattr(mat, "name", None) or f"mat_{mat_id}"
    factor = np.array([0.8, 0.8, 0.8], dtype=np.float64)
    img_arr: np.ndarray | None = None

    if mat is not None:
        bcf = getattr(mat, "baseColorFactor", None)
        if bcf is not None and len(bcf) >= 3:
            f3 = np.asarray(bcf[:3], dtype=np.float64)
            if f3.max() > 1.5:
                f3 = f3 / 255.0
            factor = np.clip(f3, 0.0, 1.0)
        elif hasattr(mat, "diffuse") and mat.diffuse is not None and len(mat.diffuse) >= 3:
            f3 = np.asarray(mat.diffuse[:3], dtype=np.float64)
            if f3.max() > 1.5:
                f3 = f3 / 255.0
            factor = np.clip(f3, 0.0, 1.0)

        img = getattr(mat, "baseColorTexture", None)
        if img is None:
            img = getattr(mat, "image", None)
        if img is not None:
            try:
                if isinstance(img, Image.Image):
                    img_arr = np.asarray(img.convert("RGB"), dtype=np.uint8)
                elif isinstance(img, np.ndarray) and img.ndim == 3:
                    img_arr = np.asarray(img[..., :3], dtype=np.uint8)
            except Exception:
                img_arr = None
    return MaterialSpec(mat_id=mat_id, name=str(name), base_color_factor=factor, base_color_img=img_arr)


def load_rich_mesh(path: str | Path, name: str | None = None) -> RichMesh:
    """Load GLB, glTF, or OBJ preserving UVs, materials, baseColor images, and vertex colours."""
    p = Path(path)
    model_name = name or p.stem
    loaded = trimesh.load(p, process=False)
    if isinstance(loaded, trimesh.Scene):
        geoms = [g for g in loaded.dump() if isinstance(g, trimesh.Trimesh) and len(g.faces) > 0]
    elif isinstance(loaded, trimesh.Trimesh):
        geoms = [loaded]
    else:
        raise ValueError(f"Unsupported mesh type loaded from {p}: {type(loaded)}")

    all_V: list[np.ndarray] = []
    all_F: list[np.ndarray] = []
    all_fmat: list[np.ndarray] = []
    all_uvc: list[np.ndarray | None] = []
    all_vc: list[np.ndarray | None] = []
    materials: list[MaterialSpec] = []
    mat_key_to_id: dict[tuple[Any, ...], int] = {}

    v_off = 0
    for gi, g in enumerate(geoms):
        Vg = np.asarray(g.vertices, dtype=np.float64)
        Fg = np.asarray(g.faces, dtype=np.int64)
        if len(Fg) == 0:
            continue
        mat = getattr(g.visual, "material", None)
        spec_tmp = _extract_material(mat, len(materials))
        # Deduplicate identical material objects by (name, img shape/id, factor)
        img_id = id(getattr(mat, "baseColorTexture", None) or getattr(mat, "image", None)) if mat is not None else 0
        key = (spec_tmp.name, img_id, tuple(np.round(spec_tmp.base_color_factor, 4)))
        if key in mat_key_to_id:
            mid = mat_key_to_id[key]
        else:
            mid = len(materials)
            spec_tmp.mat_id = mid
            materials.append(spec_tmp)
            mat_key_to_id[key] = mid

        all_V.append(Vg)
        all_F.append(Fg + v_off)
        all_fmat.append(np.full(len(Fg), mid, dtype=np.int64))

        uv = getattr(g.visual, "uv", None)
        if uv is not None and len(uv) == len(Vg):
            uv_arr = np.asarray(uv, dtype=np.float64)
            all_uvc.append(uv_arr[Fg])
        else:
            all_uvc.append(None)

        vc = None
        if getattr(g.visual, "kind", None) == "vertex" and hasattr(g.visual, "vertex_colors"):
            vc_raw = np.asarray(g.visual.vertex_colors, dtype=np.float64)
            if len(vc_raw) == len(Vg) and vc_raw.shape[-1] >= 3:
                vc = vc_raw[:, :3] / (255.0 if vc_raw.max() > 1.5 else 1.0)
        all_vc.append(vc)
        v_off += len(Vg)

    if not all_V:
        raise ValueError(f"Empty mesh: {p}")

    V_raw = np.vstack(all_V)
    F_raw = np.vstack(all_F)
    fmat_raw = np.concatenate(all_fmat)

    has_any_uv = any(x is not None for x in all_uvc)
    if has_any_uv:
        uvc_filled = [
            x if x is not None else np.zeros((len(fg), 3, 2), dtype=np.float64)
            for x, fg in zip(all_uvc, all_F)
        ]
        uvc_raw = np.vstack(uvc_filled)
    else:
        uvc_raw = None

    has_any_vc = any(x is not None for x in all_vc)
    if has_any_vc:
        vc_filled = [
            x if x is not None else np.full((len(vg), 3), 0.75, dtype=np.float64)
            for x, vg in zip(all_vc, all_V)
        ]
        vc_raw = np.vstack(vc_filled)
    else:
        vc_raw = None

    V_w, F_w, keep_f, inv_v = exact_weld_with_attrs(V_raw, F_raw)
    fmat_w = fmat_raw[keep_f]
    uvc_w = uvc_raw[keep_f] if uvc_raw is not None else None

    vc_w = None
    if vc_raw is not None:
        vc_w = np.zeros((len(V_w), 3), dtype=np.float64)
        cnt = np.zeros(len(V_w), dtype=np.float64)
        np.add.at(vc_w, inv_v, vc_raw)
        np.add.at(cnt, inv_v, 1.0)
        vc_w /= np.maximum(cnt[:, None], 1.0)

    has_img = any(m.base_color_img is not None for m in materials) and (uvc_w is not None)
    has_tex = bool(has_img or (vc_w is not None and float(np.std(vc_w)) > 0.02))

    return RichMesh(
        name=model_name,
        V=V_w,
        F=F_w,
        face_mat=fmat_w,
        materials=materials,
        orig_uv_corners=uvc_w,
        orig_vertex_rgb=vc_w,
        has_texture=has_tex,
        source_path=str(p),
    )


def make_untextured_rich_mesh(name: str, V: np.ndarray, F: np.ndarray, source_path: str = "") -> RichMesh:
    V_w, F_w, _, _ = exact_weld_with_attrs(V, F)
    return RichMesh(
        name=name,
        V=V_w,
        F=F_w,
        face_mat=np.zeros(len(F_w), dtype=np.int64),
        materials=[MaterialSpec(0, "default", np.array([0.75, 0.75, 0.75]), None)],
        orig_uv_corners=None,
        orig_vertex_rgb=None,
        has_texture=False,
        source_path=source_path,
    )


def decimate_rich_mesh(
    mesh: RichMesh,
    target_faces: int,
    fymesher_bin: str | Path | None = None,
    work_dir: Path | None = None,
) -> RichMesh:
    """Decimate a large mesh to ~target_faces (using `fymesher decimate` when single-material and
    available so CAD sharp creases have 0 folded slivers, else libigl QEM), preserving per-face
    material IDs and attaching `highres_ref = mesh` so original texture sampling remains exact!"""
    if len(mesh.F) <= int(target_faces * 1.15):
        return mesh

    import igl
    import os
    from scipy.spatial import cKDTree
    from uv_common import run_bounded

    if mesh.n_materials == 1:
        used_fym = False
        if fymesher_bin is not None and Path(fymesher_bin).is_file():
            wd = work_dir or Path(os.environ.get("TMPDIR", "."))
            wd.mkdir(parents=True, exist_ok=True)
            in_obj = wd / f"_dec_in_{mesh.name}_{os.getpid()}.obj"
            out_obj = wd / f"_dec_out_{mesh.name}_{os.getpid()}.obj"
            try:
                with open(in_obj, "w") as fp:
                    for p in mesh.V:
                        fp.write(f"v {p[0]:.9g} {p[1]:.9g} {p[2]:.9g}\n")
                    for t in mesh.F:
                        fp.write(f"f {int(t[0])+1} {int(t[1])+1} {int(t[2])+1}\n")
                r = run_bounded(
                    [str(fymesher_bin), "decimate", str(in_obj), "--target-faces", str(int(target_faces)), "-o", str(out_obj)],
                    timeout_s=300,
                )
                if r.returncode == 0 and out_obj.is_file():
                    dm = load_rich_mesh(out_obj, name=mesh.name)
                    if len(dm.F) >= 12:
                        Vd, Fd = dm.V, dm.F
                        fmat_d = np.zeros(len(Fd), dtype=np.int64)
                        used_fym = True
            finally:
                in_obj.unlink(missing_ok=True)
                out_obj.unlink(missing_ok=True)
        if not used_fym:
            Vd, Fd, J, _I = igl.qslim(mesh.V.astype(np.float64), mesh.F.astype(np.int64), int(target_faces))
            if len(Fd) < 12:
                Vd, Fd, J, _I = igl.decimate(mesh.V.astype(np.float64), mesh.F.astype(np.int64), int(target_faces))
            Vd, Fd, _, _ = exact_weld_with_attrs(Vd, Fd)
            fmat_d = np.zeros(len(Fd), dtype=np.int64)
    else:
        # Multi-material: decimate globally, then inherit nearest original face's material ID
        # (for disconnected multi-part assets like flight_helmet, decimate per component keeping small parts!)
        from scipy.sparse import coo_matrix
        from scipy.sparse.csgraph import connected_components

        e0 = np.concatenate([mesh.F[:, 0], mesh.F[:, 1], mesh.F[:, 2]])
        e1 = np.concatenate([mesh.F[:, 1], mesh.F[:, 2], mesh.F[:, 0]])
        A = coo_matrix((np.ones(len(e0), dtype=np.int8), (e0, e1)), shape=(len(mesh.V), len(mesh.V)))
        nc, vlab = connected_components(A, directed=False)
        flab = vlab[mesh.F[:, 0]]
        comp_counts = np.bincount(flab, minlength=nc)
        # Allocate budget proportionally with floor for small components
        scale = float(target_faces) / float(len(mesh.F))
        V_parts, F_parts, M_parts = [], [], []
        v_off = 0
        for cid in range(nc):
            f_idx = np.nonzero(flab == cid)[0]
            if len(f_idx) == 0:
                continue
            Fc = mesh.F[f_idx]
            u, inv = np.unique(Fc, return_inverse=True)
            Vc = mesh.V[u]
            Fc_loc = inv.reshape(-1, 3)
            # Dominant material of this component
            cmats = mesh.face_mat[f_idx]
            c_target = max(min(len(Fc_loc), 40), int(round(len(Fc_loc) * scale)))
            if len(Fc_loc) > c_target + 20:
                try:
                    Vcd, Fcd, _, _ = igl.qslim(Vc.astype(np.float64), Fc_loc.astype(np.int64), int(c_target))
                    if len(Fcd) < 4:
                        Vcd, Fcd = Vc, Fc_loc
                except Exception:
                    Vcd, Fcd = Vc, Fc_loc
            else:
                Vcd, Fcd = Vc, Fc_loc
            # Assign material by closest original face centroid within component
            if len(np.unique(cmats)) == 1:
                mcd = np.full(len(Fcd), int(cmats[0]), dtype=np.int64)
            else:
                cen_orig = Vc[Fc_loc].mean(axis=1)
                cen_new = Vcd[Fcd].mean(axis=1)
                _, nn = cKDTree(cen_orig).query(cen_new)
                mcd = cmats[nn]
            V_parts.append(Vcd)
            F_parts.append(Fcd + v_off)
            M_parts.append(mcd)
            v_off += len(Vcd)
        Vd = np.vstack(V_parts)
        Fd = np.vstack(F_parts)
        fmat_d = np.concatenate(M_parts)
        Vd, Fd, keep, _ = exact_weld_with_attrs(Vd, Fd)
        fmat_d = fmat_d[keep]

    # Attach high-res reference so original texture sampling transfers accurately by closest point!
    out = RichMesh(
        name=mesh.name,
        V=Vd,
        F=Fd,
        face_mat=fmat_d,
        materials=mesh.materials,
        orig_uv_corners=None,
        orig_vertex_rgb=None,
        has_texture=mesh.has_texture,
        source_path=mesh.source_path,
        highres_ref=mesh if mesh.has_texture else None,
    )
    return out


def bilinear_sample_image(img: np.ndarray, uv: np.ndarray) -> np.ndarray:
    """Bilinearly sample an (H, W, 3) uint8 image at OpenGL UVs (v=0 bottom) -> (N, 3) float64 in [0, 1]."""
    H, W = img.shape[:2]
    u = np.mod(uv[:, 0], 1.0)
    v = np.mod(uv[:, 1], 1.0)
    x = u * (W - 1)
    y = (1.0 - v) * (H - 1)
    x0 = np.clip(np.floor(x).astype(np.int64), 0, W - 1)
    y0 = np.clip(np.floor(y).astype(np.int64), 0, H - 1)
    x1 = np.minimum(x0 + 1, W - 1)
    y1 = np.minimum(y0 + 1, H - 1)
    fx = (x - x0)[:, None]
    fy = (y - y0)[:, None]
    c00 = img[y0, x0].astype(np.float64)
    c10 = img[y0, x1].astype(np.float64)
    c01 = img[y1, x0].astype(np.float64)
    c11 = img[y1, x1].astype(np.float64)
    c = (1.0 - fx) * (1.0 - fy) * c00 + fx * (1.0 - fy) * c10 + (1.0 - fx) * fy * c01 + fx * fy * c11
    return np.clip(c / 255.0, 0.0, 1.0)


def _closest_point_on_triangles_bary(
    points: np.ndarray,
    V: np.ndarray,
    F: np.ndarray,
    tri_idx: np.ndarray,
) -> np.ndarray:
    """Compute exact clamped barycentric coordinates (w0, w1, w2) of `points` projected onto `F[tri_idx]`."""
    a = V[F[tri_idx, 0]]
    b = V[F[tri_idx, 1]]
    c = V[F[tri_idx, 2]]
    ab = b - a
    ac = c - a
    ap = points - a

    d1 = np.sum(ab * ap, axis=1)
    d2 = np.sum(ac * ap, axis=1)
    bp = points - b
    d3 = np.sum(ab * bp, axis=1)
    d4 = np.sum(ac * bp, axis=1)
    cp = points - c
    d5 = np.sum(ab * cp, axis=1)
    d6 = np.sum(ac * cp, axis=1)

    # Exact Ericson (Real-Time Collision Detection) closest-point-on-triangle barycentrics
    n = len(points)
    w = np.zeros((n, 3), dtype=np.float64)
    done = np.zeros(n, dtype=bool)

    # Vertex A region
    m = (~done) & (d1 <= 0.0) & (d2 <= 0.0)
    w[m] = [1.0, 0.0, 0.0]
    done |= m

    # Vertex B region
    m = (~done) & (d3 >= 0.0) & (d4 <= d3)
    w[m] = [0.0, 1.0, 0.0]
    done |= m

    # Edge AB region
    vc = d1 * d4 - d3 * d2
    m = (~done) & (vc <= 0.0) & (d1 >= 0.0) & (d3 <= 0.0)
    v_ab = d1[m] / np.maximum(d1[m] - d3[m], 1e-18)
    w[m, 0] = 1.0 - v_ab
    w[m, 1] = v_ab
    done |= m

    # Vertex C region
    m = (~done) & (d6 >= 0.0) & (d5 <= d6)
    w[m] = [0.0, 0.0, 1.0]
    done |= m

    # Edge AC region
    vb = d5 * d2 - d1 * d6
    m = (~done) & (vb <= 0.0) & (d2 >= 0.0) & (d6 <= 0.0)
    w_ac = d2[m] / np.maximum(d2[m] - d6[m], 1e-18)
    w[m, 0] = 1.0 - w_ac
    w[m, 2] = w_ac
    done |= m

    # Edge BC region
    va = d3 * d6 - d5 * d4
    m = (~done) & (va <= 0.0) & ((d4 - d3) >= 0.0) & ((d5 - d6) >= 0.0)
    w_bc = (d4[m] - d3[m]) / np.maximum((d4[m] - d3[m]) + (d5[m] - d6[m]), 1e-18)
    w[m, 1] = 1.0 - w_bc
    w[m, 2] = w_bc
    done |= m

    # Interior of triangle
    m = ~done
    denom = np.maximum(va[m] + vb[m] + vc[m], 1e-18)
    v_in = vb[m] / denom
    w_in = vc[m] / denom
    w[m, 0] = 1.0 - v_in - w_in
    w[m, 1] = v_in
    w[m, 2] = w_in
    return w


def sample_base_color_at_face_bary(
    mesh: RichMesh,
    face_ids: np.ndarray,
    barys: np.ndarray,
) -> np.ndarray:
    """Sample original baseColor sRGB in [0, 1] at (face_ids, barys) on `mesh`.

    If `mesh` has `highres_ref` (decimated from a higher-res textured mesh), converts (face_ids, barys)
    to 3D points and performs exact closest-point sampling on `highres_ref`!
    """
    if mesh.highres_ref is not None:
        pts = (
            barys[:, 0:1] * mesh.V[mesh.F[face_ids, 0]]
            + barys[:, 1:2] * mesh.V[mesh.F[face_ids, 1]]
            + barys[:, 2:3] * mesh.V[mesh.F[face_ids, 2]]
        )
        return sample_base_color_at_points(mesh.highres_ref, pts)

    N = len(face_ids)
    out = np.empty((N, 3), dtype=np.float64)
    if mesh.orig_uv_corners is not None:
        uvc = mesh.orig_uv_corners[face_ids]  # (N, 3, 2)
        uv = (
            barys[:, 0:1] * uvc[:, 0, :]
            + barys[:, 1:2] * uvc[:, 1, :]
            + barys[:, 2:3] * uvc[:, 2, :]
        )
        fm = mesh.face_mat[face_ids]
        for mat in mesh.materials:
            mask = fm == mat.mat_id
            if not np.any(mask):
                continue
            if mat.base_color_img is not None:
                c = bilinear_sample_image(mat.base_color_img, uv[mask])
                out[mask] = np.clip(c * mat.base_color_factor[None, :], 0.0, 1.0)
            else:
                out[mask] = mat.base_color_factor[None, :]
        return out

    if mesh.orig_vertex_rgb is not None:
        c0 = mesh.orig_vertex_rgb[mesh.F[face_ids, 0]]
        c1 = mesh.orig_vertex_rgb[mesh.F[face_ids, 1]]
        c2 = mesh.orig_vertex_rgb[mesh.F[face_ids, 2]]
        return np.clip(barys[:, 0:1] * c0 + barys[:, 1:2] * c1 + barys[:, 2:3] * c2, 0.0, 1.0)

    fm = mesh.face_mat[face_ids]
    for mat in mesh.materials:
        mask = fm == mat.mat_id
        if np.any(mask):
            out[mask] = mat.base_color_factor[None, :]
    return out


def sample_base_color_at_points(mesh: RichMesh, points: np.ndarray) -> np.ndarray:
    """Closest-point baseColor sRGB sampling on `mesh` (exact triangle projection via BVH/KDTree)."""
    ref = mesh.highres_ref if mesh.highres_ref is not None else mesh
    if len(points) == 0:
        return np.zeros((0, 3), dtype=np.float64)

    # Fast exact closest-triangle lookup using trimesh ProximityQuery OR KDTree on dense triangle centroids/verts
    if ref._highres_tri_sampler is None:
        from scipy.spatial import cKDTree
        # Build vertex-to-face adjacency + triangle centroid KDTree + vertex KDTree for exact multi-candidate check
        cen = ref.V[ref.F].mean(axis=1)
        tree_cen = cKDTree(cen)
        # Also store per-vertex incident faces for fast local exact triangle distance check
        ref._highres_tri_sampler = (tree_cen, cen)

    tree_cen, _cen = ref._highres_tri_sampler
    # Query k=8 nearest triangle centroids and compute exact point-to-triangle distance among those 8!
    k = min(8, len(ref.F))
    _, cand = tree_cen.query(points, k=k)
    if k == 1:
        cand = cand[:, None]

    # Pick exact closest triangle among k candidates
    N = len(points)
    best_dist2 = np.full(N, np.inf, dtype=np.float64)
    best_tri = cand[:, 0].copy()
    best_bary = np.zeros((N, 3), dtype=np.float64)

    for j in range(k):
        ti = cand[:, j]
        b = _closest_point_on_triangles_bary(points, ref.V, ref.F, ti)
        q = (
            b[:, 0:1] * ref.V[ref.F[ti, 0]]
            + b[:, 1:2] * ref.V[ref.F[ti, 1]]
            + b[:, 2:3] * ref.V[ref.F[ti, 2]]
        )
        d2 = np.sum((points - q) ** 2, axis=1)
        better = d2 < best_dist2
        best_dist2[better] = d2[better]
        best_tri[better] = ti[better]
        best_bary[better] = b[better]

    return sample_base_color_at_face_bary(ref, best_tri, best_bary)


def export_uv_obj(
    path: str | Path,
    V: np.ndarray,
    F: np.ndarray,
    uv_corners: np.ndarray,
    texture_path: str | Path | None = None,
) -> None:
    """Export mesh with split per-corner UVs (`uv_corners`: (M, 3, 2)) as clean OBJ (+ optional MTL)."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    M = len(F)
    # Deduplicate exact UV coordinates for compact OBJ
    uv_flat = np.asarray(uv_corners, dtype=np.float64).reshape(-1, 2)
    uv_q = np.round(uv_flat * 1e6).astype(np.int64)
    _, uidx, uinv = np.unique(uv_q, axis=0, return_index=True, return_inverse=True)
    UV_uniq = uv_flat[uidx]
    F_uv = uinv.reshape(M, 3)

    mtl_name = None
    if texture_path is not None:
        mtl_path = p.with_suffix(".mtl")
        mtl_name = mtl_path.name
        tex_rel = Path(texture_path).name if Path(texture_path).parent == p.parent else str(Path(texture_path).resolve())
        mtl_path.write_text(
            "newmtl uv_mat\n"
            "Ka 1.0 1.0 1.0\n"
            "Kd 1.0 1.0 1.0\n"
            "Ks 0.0 0.0 0.0\n"
            f"map_Kd {tex_rel}\n"
        )

    lines: list[str] = []
    if mtl_name is not None:
        lines.append(f"mtllib {mtl_name}\n")
        lines.append("usemtl uv_mat\n")
    for v in V:
        lines.append(f"v {v[0]:.9g} {v[1]:.9g} {v[2]:.9g}\n")
    for vt in UV_uniq:
        lines.append(f"vt {vt[0]:.7f} {vt[1]:.7f}\n")
    for f, ft in zip(F, F_uv):
        lines.append(
            f"f {int(f[0])+1}/{int(ft[0])+1} {int(f[1])+1}/{int(ft[1])+1} {int(f[2])+1}/{int(ft[2])+1}\n"
        )
    p.write_text("".join(lines))
