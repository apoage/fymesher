"""Template library manifest loader, O(N) geometric descriptor, and cheap pre-filter (FYM-T2).

Zero CLI dependencies, zero neural nets: works straight from committed `templates/<id>/manifest.json`
and optional external cache `~/.cache/fymesher-bench-templates/`.
"""
from __future__ import annotations

import json
import math
from collections import Counter, defaultdict, deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from scipy.spatial import cKDTree

from common import (
    REPO_ROOT,
    compute_face_normals_areas,
    compute_vertex_normals,
    read_obj_polygons,
    sample_surface_uniform,
    weld_exact_vertices,
)

DEFAULT_TEMPLATES_ROOT = REPO_ROOT / "templates"
DEFAULT_EXTERNAL_CACHE = Path.home() / ".cache" / "fymesher-bench-templates"
MAX_COMMITTED_TEMPLATE_BYTES = 2_000_000  # 2 MB brief rule


@dataclass
class TemplateManifest:
    id: str
    template_class: str
    description: str
    source: str
    source_url: str
    licence: str
    licence_verified: str
    attribution: str
    storage: str  # "committed" | "external"
    fit_mode: str  # "pca_head" | "lbs_body" | "lbs_quadruped" | "lbs_hand" | "head_generic" | "animal_head" | "rigid_nicp" | "primitive"
    gate_profile: str
    symmetry_plane: dict[str, Any]
    lods: list[dict[str, Any]]
    feature_loops: dict[str, list[int]]
    skeleton_joints: dict[str, Any] | None
    expects: dict[str, Any]
    manifest_dir: Path
    external_assets: dict[str, Any] = field(default_factory=dict)
    raw: dict[str, Any] = field(default_factory=dict)


@dataclass
class LibraryTemplate:
    manifest: TemplateManifest
    lods: list[dict[str, Any]]
    # Optional parametric / rig / anatomical metadata
    shape_basis: np.ndarray | None = None
    mode_names: list[str] | None = None
    lm68_hi: np.ndarray | None = None
    face_front_hi: np.ndarray | None = None
    nose_idx_hi: int | None = None
    mouth_idx_hi: np.ndarray | None = None
    joint_names: list[str] | None = None
    joint_parents: list[int] | None = None
    joint_pos: np.ndarray | None = None
    dof_specs: list[dict[str, Any]] | None = None

    @property
    def id(self) -> str:
        return self.manifest.id

    @property
    def kind(self) -> str:
        """Backwards-compatible kind accessor for T1 code paths."""
        return self.manifest.template_class

    @property
    def source(self) -> str:
        return self.manifest.source

    @property
    def license(self) -> str:
        return self.manifest.licence


def _validate_manifest_dict(data: dict[str, Any], path: Path) -> None:
    required = ("schema", "id", "class", "licence", "source_url", "lods", "feature_loops", "symmetry_plane", "expects")
    missing = [k for k in required if k not in data]
    if missing:
        raise ValueError(f"manifest {path} missing required fields: {missing}")
    if data["schema"] != "fymesher.template/1":
        raise ValueError(f"unsupported manifest schema in {path}: {data['schema']!r}")
    if not isinstance(data["lods"], list) or len(data["lods"]) == 0:
        raise ValueError(f"manifest {path} must declare at least one LOD")
    for lv in data["lods"]:
        for k in ("name", "file", "quads"):
            if k not in lv:
                raise ValueError(f"manifest {path} LOD entry missing {k!r}")


def discover_manifests(
    templates_root: Path = DEFAULT_TEMPLATES_ROOT,
    *,
    classes: list[str] | None = None,
) -> list[TemplateManifest]:
    """Scan `templates/<id>/manifest.json` and return validated TemplateManifest records."""
    root = Path(templates_root)
    if not root.is_dir():
        raise FileNotFoundError(f"templates directory not found: {root}")
    manifests: list[TemplateManifest] = []
    class_filter = set(classes) if classes else None
    for sub in sorted(root.iterdir()):
        if not sub.is_dir():
            continue
        mp = sub / "manifest.json"
        if not mp.is_file():
            continue
        data = json.loads(mp.read_text(encoding="utf-8"))
        _validate_manifest_dict(data, mp)
        if class_filter is not None and data["class"] not in class_filter and data["id"] not in class_filter:
            continue
        manifests.append(
            TemplateManifest(
                id=str(data["id"]),
                template_class=str(data["class"]),
                description=str(data.get("description", "")),
                source=str(data.get("source", "")),
                source_url=str(data["source_url"]),
                licence=str(data["licence"]),
                licence_verified=str(data.get("licence_verified", "")),
                attribution=str(data.get("attribution", "")),
                storage=str(data.get("storage", "committed")),
                fit_mode=str(data.get("fit_mode", "rigid_nicp")),
                gate_profile=str(data.get("gate_profile", data["class"])),
                symmetry_plane=dict(data["symmetry_plane"]),
                lods=list(data["lods"]),
                feature_loops=dict(data["feature_loops"]),
                skeleton_joints=data.get("skeleton_joints"),
                expects=dict(data["expects"]),
                manifest_dir=sub,
                external_assets=dict(data.get("external_assets", {})),
                raw=data,
            )
        )
    return manifests


def _resolve_asset_path(
    manifest: TemplateManifest,
    rel_name: str,
    external_cache: Path = DEFAULT_EXTERNAL_CACHE,
) -> Path:
    local_p = manifest.manifest_dir / rel_name
    if local_p.is_file():
        return local_p
    ext_p = Path(external_cache) / "compiled" / manifest.id / rel_name
    if ext_p.is_file():
        return ext_p
    raise FileNotFoundError(
        f"template asset {rel_name!r} for {manifest.id!r} not found at {local_p} or {ext_p}; "
        f"run scripts/spikes/template/build_library.py to populate external cache"
    )


def load_library_template(
    manifest: TemplateManifest,
    *,
    external_cache: Path = DEFAULT_EXTERNAL_CACHE,
) -> LibraryTemplate:
    """Load LOD quad meshes, lineage, masks, feature loops, and optional PCA/LBS rig."""
    meta_path = _resolve_asset_path(manifest, "meta.npz", external_cache)
    meta = np.load(meta_path, allow_pickle=False)

    lods: list[dict[str, Any]] = []
    for k, lv_spec in enumerate(manifest.lods):
        obj_p = _resolve_asset_path(manifest, str(lv_spec["file"]), external_cache)
        V, F_list = read_obj_polygons(obj_p)
        Q = np.asarray(F_list, dtype=np.int32)
        if Q.ndim != 2 or Q.shape[1] != 4:
            raise ValueError(f"template {manifest.id} {lv_spec['name']} is not pure quads: shape={Q.shape}")
        offsets = meta[f"lod{k}_grp_offsets"]
        flat = meta[f"lod{k}_grp_flat"]
        groups = [flat[offsets[i] : offsets[i + 1]] for i in range(len(offsets) - 1)]
        entry: dict[str, Any] = {
            "name": str(lv_spec["name"]),
            "V": V.astype(np.float64),
            "Q": Q,
            "N_rest": compute_vertex_normals(V, Q),
            "rep_fine": meta[f"lod{k}_rep_fine"].astype(np.int32),
            "fine_groups": groups,
            "loops": json.loads(str(meta[f"lod{k}_loops_json"])),
        }
        for mask_key in ("face_core", "central_face", "head_only", "core_mask"):
            full_key = f"lod{k}_{mask_key}"
            if full_key in meta:
                entry[mask_key] = meta[full_key].astype(bool)
        w_key = f"lod{k}_W"
        if w_key in meta:
            entry["W"] = meta[w_key].astype(np.float64)
        lods.append(entry)

    tpl = LibraryTemplate(manifest=manifest, lods=lods)

    # Optional shape basis (either inline in meta.npz or in external shape_basis.npz)
    if "shape_basis" in meta:
        tpl.shape_basis = meta["shape_basis"].astype(np.float64)
        tpl.mode_names = [str(x) for x in meta["mode_names"]]
    elif manifest.external_assets.get("shape_basis"):
        sb_rel = str(manifest.external_assets["shape_basis"])
        sb_path = Path(external_cache) / sb_rel
        if sb_path.is_file():
            sb = np.load(sb_path, allow_pickle=False)
            tpl.shape_basis = sb["shape_basis"].astype(np.float64)
            tpl.mode_names = [str(x) for x in sb["mode_names"]]

    if "lm68_hi" in meta:
        tpl.lm68_hi = meta["lm68_hi"].astype(np.int32)
    if "face_front_hi" in meta:
        tpl.face_front_hi = meta["face_front_hi"].astype(bool)
    elif "face_core" in lods[-1]:
        tpl.face_front_hi = lods[-1]["face_core"]
    if "nose_idx_hi" in meta:
        tpl.nose_idx_hi = int(meta["nose_idx_hi"])
    if "mouth_idx_hi" in meta:
        tpl.mouth_idx_hi = meta["mouth_idx_hi"].astype(np.int32)

    if "joint_names" in meta:
        tpl.joint_names = [str(x) for x in meta["joint_names"]]
        tpl.joint_parents = [int(x) for x in meta["joint_parents"]]
        tpl.joint_pos = meta["joint_pos"].astype(np.float64)
    if "dof_specs_json" in meta:
        tpl.dof_specs = json.loads(str(meta["dof_specs_json"]))

    return tpl


def _pca_ratios(pts: np.ndarray) -> tuple[np.ndarray, np.ndarray, float, float]:
    c = pts.mean(axis=0)
    X = pts - c
    cov = (X.T @ X) / max(len(X), 1)
    evals, evecs = np.linalg.eigh(cov)
    order = np.argsort(evals)[::-1]
    evals = np.maximum(evals[order], 1e-15)
    U = evecs[:, order]
    if np.linalg.det(U) < 0:
        U[:, 2] = -U[:, 2]
    s = np.sqrt(evals)
    return c, U, float(s[1] / max(s[0], 1e-12)), float(s[2] / max(s[0], 1e-12))


def _bilateral_symmetry_pca(pts: np.ndarray, c: np.ndarray, U: np.ndarray, diag: float) -> tuple[float, float, int]:
    """Cheapest O(N log N) reflection symmetry across the 3 PCA planes; returns (best_p50, best_p85, best_axis)."""
    Pl = (pts - c) @ U
    tree = cKDTree(Pl)
    best_p50, best_p85, best_ax = 1.0, 1.0, 0
    for ax in range(3):
        Pm = Pl.copy()
        Pm[:, ax] = -Pm[:, ax]
        d, _ = tree.query(Pm, workers=1)
        d_rel = d / max(diag, 1e-12)
        p50 = float(np.median(d_rel))
        p85 = float(np.quantile(d_rel, 0.85))
        if p85 < best_p85:
            best_p50, best_p85, best_ax = p50, p85, ax
    return best_p50, best_p85, best_ax


def compute_mesh_descriptor(V: np.ndarray, F: np.ndarray, *, seed: int = 42) -> dict[str, Any]:
    """Compute O(N) topological + geometric hints used by manifest pre-filters."""
    V, F = weld_exact_vertices(V, F)
    n_v = int(len(V))
    n_f = int(len(F))
    if n_v == 0 or n_f == 0:
        raise ValueError("empty mesh")
    bbox_min = V.min(axis=0)
    bbox_max = V.max(axis=0)
    diag = float(np.linalg.norm(bbox_max - bbox_min))

    # Build undirected edge counts & face adjacency (fast vectorized edge sort)
    e01 = np.sort(F[:, [0, 1]], axis=1)
    e12 = np.sort(F[:, [1, 2]], axis=1)
    e20 = np.sort(F[:, [2, 0]], axis=1)
    all_e = np.vstack([e01, e12, e20])
    f_ids = np.tile(np.arange(n_f, dtype=np.int32), 3)
    # Lexicographic sort via 64-bit keys
    keys = all_e[:, 0].astype(np.int64) * np.int64(n_v + 1) + all_e[:, 1].astype(np.int64)
    order = np.argsort(keys)
    keys_s = keys[order]
    f_ids_s = f_ids[order]
    uniq_k, idx_start, counts = np.unique(keys_s, return_index=True, return_counts=True)
    n_edges = int(len(uniq_k))
    n_bnd = int(np.sum(counts == 1))
    n_nm = int(np.sum(counts > 2))
    bnd_share = float(n_bnd / max(n_edges, 1))
    nm_share = float(n_nm / max(n_edges, 1))

    # Dihedral crease share (> 35 deg) on manifold interior edges AFTER 2 passes of light 1-ring
    # smoothing so scan/voxel micro-noise does not masquerade as hard-surface CAD creases!
    _, fa = compute_face_normals_areas(V, F)
    u_arr = (uniq_k // np.int64(n_v + 1)).astype(np.int32)
    v_arr = (uniq_k % np.int64(n_v + 1)).astype(np.int32)
    Vs = V.copy()
    deg_v = np.zeros(n_v, dtype=np.float64)
    np.add.at(deg_v, u_arr, 1.0)
    np.add.at(deg_v, v_arr, 1.0)
    deg_safe = np.maximum(deg_v, 1.0)[:, None]
    for _ in range(2):
        acc = np.zeros_like(Vs)
        np.add.at(acc, u_arr, Vs[v_arr])
        np.add.at(acc, v_arr, Vs[u_arr])
        Vs = 0.5 * Vs + 0.5 * (acc / deg_safe)
    fn_s, _ = compute_face_normals_areas(Vs, F)
    int_mask = counts == 2
    if np.any(int_mask):
        i_starts = idx_start[int_mask]
        fa_idx = f_ids_s[i_starts]
        fb_idx = f_ids_s[i_starts + 1]
        dots = np.sum(fn_s[fa_idx] * fn_s[fb_idx], axis=1)
        cos35 = math.cos(math.radians(35.0))
        crease_35 = float(np.mean(dots < cos35))
    else:
        crease_35 = 0.0

    # Connected components via C-speed SciPy csgraph (10-30x faster than Python loop on 600k-tri meshes!)
    from scipy import sparse as _sp
    from scipy.sparse.csgraph import connected_components as _cc

    adj_g = _sp.coo_matrix((np.ones(len(u_arr), dtype=np.int8), (u_arr, v_arr)), shape=(n_v, n_v))
    _, v_labels = _cc(adj_g, directed=False, return_labels=True)
    roots = v_labels[F[:, 0]]
    max_lbl = int(roots.max()) + 1
    area_by_lbl = np.bincount(roots, weights=fa, minlength=max_lbl)
    nonzero_lbls = np.flatnonzero(area_by_lbl > 0.0)
    n_comps = int(len(nonzero_lbls))
    total_area = float(fa.sum())
    main_lbl = int(nonzero_lbls[np.argmax(area_by_lbl[nonzero_lbls])]) if n_comps > 0 else 0
    main_comp_area_share = float(area_by_lbl[main_lbl] / max(total_area, 1e-18)) if n_comps > 0 else 0.0
    sig_comps = int(np.sum(area_by_lbl[nonzero_lbls] >= 0.002 * total_area)) if n_comps > 0 else 0

    # Euler characteristic & genus estimate (Euler V-E+F = 2-2g ONLY holds when strictly closed manifold: n_bnd==0 & n_nm==0!)
    used_v = int(len(np.unique(F)))
    euler = used_v - n_edges + n_f
    strict_closed = n_bnd == 0 and n_nm == 0
    closed = bnd_share < 0.005 and nm_share < 0.005
    genus_est: int | None = None
    if strict_closed and n_comps == 1:
        genus_est = max(0, (2 - euler) // 2)
    elif closed and sig_comps == 1:
        # Estimate on largest component only when strictly closed manifold (0 boundary, 0 non-manifold)
        f_main = F[roots == main_lbl]
        e_m = np.vstack([np.sort(f_main[:, [0, 1]], 1), np.sort(f_main[:, [1, 2]], 1), np.sort(f_main[:, [2, 0]], 1)])
        km = e_m[:, 0].astype(np.int64) * np.int64(n_v + 1) + e_m[:, 1].astype(np.int64)
        _, cm = np.unique(km, return_counts=True)
        if int(np.sum(cm == 1)) == 0 and int(np.sum(cm > 2)) == 0:
            chi_m = int(len(np.unique(f_main))) - len(cm) + len(f_main)
            genus_est = max(0, (2 - chi_m) // 2)

    # Area-uniform PCA ratios + bilateral symmetry on 2,500 samples
    pts, _ = sample_surface_uniform(V, F, n_samples=2500, seed=seed, smooth_normals=False)
    c, U, r2, r3 = _pca_ratios(pts)
    sym50, sym85, sym_ax = _bilateral_symmetry_pca(pts, c, U, diag)

    # Also compute +/-u1 45% end-cap PCA & symmetry for elongated partial-match candidates (e.g. bust on plinth)
    endcaps: list[dict[str, float]] = []
    if r2 < 0.72:
        proj = (pts - c) @ U[:, 0]
        p_lo, p_hi = float(proj.min()), float(proj.max())
        span = max(p_hi - p_lo, 1e-9)
        for sgn in (1.0, -1.0):
            mask = (proj >= p_hi - 0.45 * span) if sgn > 0 else (proj <= p_lo + 0.45 * span)
            if int(mask.sum()) >= 120:
                pe = pts[mask]
                de = float(np.linalg.norm(pe.max(0) - pe.min(0)))
                ce, Ue, er2, er3 = _pca_ratios(pe)
                es50, es85, _ = _bilateral_symmetry_pca(pe, ce, Ue, de)
                endcaps.append({
                    "pca_ratio_2": round(er2, 4),
                    "pca_ratio_3": round(er3, 4),
                    "bilateral_sym_p50": round(es50, 4),
                    "bilateral_sym_p85": round(es85, 4),
                })

    return {
        "n_verts": n_v,
        "n_faces": n_f,
        "n_edges": n_edges,
        "bbox_diag": round(diag, 6),
        "components": n_comps,
        "significant_components": sig_comps,
        "main_comp_area_share": round(main_comp_area_share, 4),
        "boundary_edges": n_bnd,
        "boundary_edge_share": round(bnd_share, 5),
        "non_manifold_edges": n_nm,
        "non_manifold_edge_share": round(nm_share, 5),
        "closed": closed,
        "euler_char": int(euler),
        "genus_est": genus_est,
        "crease_share_35deg": round(crease_35, 4),
        "pca_ratio_2": round(r2, 4),
        "pca_ratio_3": round(r3, 4),
        "bilateral_sym_p50": round(sym50, 4),
        "bilateral_sym_p85": round(sym85, 4),
        "bilateral_sym_axis": int(sym_ax),
        "endcaps": endcaps,
    }


def prefilter_manifest(manifest: TemplateManifest, desc: dict[str, Any]) -> tuple[bool, list[str]]:
    """Cheap O(N) pre-filter checking manifest['expects'] against input mesh descriptor.

    Returns (passes, rejection_reasons). Every check produces a human-readable threshold comparison.
    """
    exp = manifest.expects
    reasons: list[str] = []

    max_comp = exp.get("max_components")
    if max_comp is not None and desc["components"] > int(max_comp):
        # Allow minor dust debris only if main component dominates AND raw components aren't extreme
        if not (desc["significant_components"] <= int(max_comp) and desc["main_comp_area_share"] >= 0.96 and desc["components"] <= int(max_comp) * 2):
            reasons.append(f"components={desc['components']}>{max_comp}")

    max_bnd = exp.get("max_boundary_edge_share")
    if max_bnd is not None and desc["boundary_edge_share"] > float(max_bnd):
        reasons.append(f"boundary_edge_share={desc['boundary_edge_share']:.4f}>{max_bnd}")

    if exp.get("require_closed", False) and not desc["closed"]:
        reasons.append(f"not_closed(bnd_share={desc['boundary_edge_share']:.4f})")

    max_genus = exp.get("max_genus")
    if max_genus is not None and desc["genus_est"] is not None and desc["genus_est"] > int(max_genus):
        reasons.append(f"genus_est={desc['genus_est']}>{max_genus}")

    max_crease = exp.get("max_crease_share_35deg")
    if max_crease is not None and desc["crease_share_35deg"] > float(max_crease):
        reasons.append(f"crease_share_35deg={desc['crease_share_35deg']:.3f}>{max_crease}")

    min_crease = exp.get("min_crease_share_35deg")
    if min_crease is not None and desc["crease_share_35deg"] < float(min_crease):
        reasons.append(f"crease_share_35deg={desc['crease_share_35deg']:.3f}<{min_crease}")

    # Aspect ratio check: for partial-capable templates (heads), accept if EITHER global OR an end-cap matches!
    supports_partial = bool(exp.get("supports_partial", False))
    r2_rng = exp.get("pca_ratio_2")
    r3_rng = exp.get("pca_ratio_3")

    def _in_aspect(r2_val: float, r3_val: float) -> bool:
        ok2 = True if r2_rng is None else (float(r2_rng[0]) <= r2_val <= float(r2_rng[1]))
        ok3 = True if r3_rng is None else (float(r3_rng[0]) <= r3_val <= float(r3_rng[1]))
        return ok2 and ok3

    aspect_ok = _in_aspect(desc["pca_ratio_2"], desc["pca_ratio_3"])
    if not aspect_ok and supports_partial and desc["endcaps"]:
        aspect_ok = any(_in_aspect(ec["pca_ratio_2"], ec["pca_ratio_3"]) for ec in desc["endcaps"])
    if not aspect_ok:
        reasons.append(
            f"pca_ratios=({desc['pca_ratio_2']:.2f},{desc['pca_ratio_3']:.2f}) outside "
            f"r2={r2_rng}, r3={r3_rng}"
        )

    # Bilateral symmetry check (only for templates requiring symmetry; partial templates check end-caps too)
    sym_max = exp.get("bilateral_sym_p85_max")
    if sym_max is not None:
        sym_ok = desc["bilateral_sym_p85"] <= float(sym_max)
        if not sym_ok and supports_partial and desc["endcaps"]:
            sym_ok = any(ec["bilateral_sym_p85"] <= float(sym_max) for ec in desc["endcaps"])
        if not sym_ok:
            reasons.append(f"bilateral_sym_p85={desc['bilateral_sym_p85']:.4f}>{sym_max}")

    return (len(reasons) == 0), reasons
