"""Shared utilities for the FYM-K1 ring-landmarks spike (Python-only, zero ML)."""
from __future__ import annotations

import json
import os
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import igl
import numpy as np
import scipy.sparse as sp
import trimesh


BENCH_ROOT = Path.home() / ".cache" / "fymesher-bench"

# Public/synthetic test suite (zero private/ paths).
PUBLIC_MODELS: dict[str, dict[str, Any]] = {
    "synth_face": {
        "path": None,  # generated procedurally by synth_face.py
        "role": "SYNTH-head",
        "expect_accept": True,
        "view_front": [0.0, 0.0, 1.0],
        "view_up": [0.0, 1.0, 0.0],
        "description": "Synthetic schematic face (sphere + 2 sockets + mouth slit + nose + 2 ears)",
    },
    "lincoln_mask": {
        "path": BENCH_ROOT / "raw/si-lincoln-life-mask/abraham-lincoln-mills-life-mask-150k-4096.glb",
        "role": "POS-human-head",
        "expect_accept": True,
        "view_front": [0.0, 0.25, 1.0],
        "view_up": [0.0, 1.0, -0.25],
        "description": "Smithsonian Abraham Lincoln life mask (T1 human head 1)",
    },
    "helen_bust": {
        "path": BENCH_ROOT / "raw/si-helen-keller-bust/HK_NPG_75_16-150k-4096.glb",
        "role": "POS-human-bust",
        "expect_accept": True,
        "view_front": [0.0, 0.0, 1.0],
        "view_up": [0.0, 1.0, 0.0],
        "description": "Smithsonian Helen Keller bust on plinth (T1 human head 2)",
    },
    "nerdy_bear": {
        "path": BENCH_ROOT / "raw/arena-instantmesh-nerdy-bear/a_nerdy_bear_wearing_glasses_and_a_bowtie.glb",
        "role": "POS-stylised-animal",
        "expect_accept": True,
        "view_front": [0.0, 0.0, -1.0],
        "view_up": [0.0, 1.0, 0.0],
        "description": "Stylised bear with glasses and bowtie (declined by T1 template)",
    },
    "armadillo": {
        "path": BENCH_ROOT / "converted/stanford-armadillo.obj",
        "role": "POS-creature",
        "expect_accept": True,
        "view_front": [0.0, 0.0, -1.0],
        "view_up": [0.0, 1.0, 0.0],
        "description": "Stanford armadillo (creature head with ears, eyes, snout, mouth + limbs)",
    },
    "spar3d_fox": {
        "path": BENCH_ROOT / "raw/arena-spar3d-fox/a_fox.glb",
        "role": "POS-animal",
        "expect_accept": True,
        "view_front": [0.0, 0.0, -1.0],
        "view_up": [0.0, 1.0, 0.0],
        "description": "Stylised seated fox (public animal: ears, snout, eye recesses, tail)",
    },
    "crane_spot": {
        "path": BENCH_ROOT / "raw/crane-spot/spot_triangulated.obj",
        "role": "POS-animal",
        "expect_accept": True,
        "view_front": [0.0, 0.0, -1.0],
        "view_up": [0.0, 1.0, 0.0],
        "description": "Spot the cow (public smooth animal: horns, ears, snout, legs, tail)",
    },
    "coast_rocks": {
        "path": BENCH_ROOT / "raw/ph-coast-rocks-01/coast_rocks_01_1k.gltf",
        "role": "NEG-rock",
        "expect_accept": False,
        "view_front": [0.0, 1.0, 0.2],
        "view_up": [0.0, 0.2, -1.0],
        "description": "Polyhaven coastal rocks slab (negative control 1)",
    },
    "gopro_clamp": {
        "path": BENCH_ROOT / "converted/t10k-1483721-gopro-longboard-clamp.obj",
        "role": "NEG-cad",
        "expect_accept": False,
        "view_front": [0.0, 0.2, 1.0],
        "view_up": [0.0, 1.0, -0.2],
        "description": "GoPro longboard clamp CAD part (negative control 2)",
    },
}


@dataclass
class MeshData:
    """Clean indexed triangle mesh in original and normalized coordinates."""
    V: np.ndarray          # (N, 3) float64 in original world coords
    F: np.ndarray          # (M, 3) int64
    center: np.ndarray     # (3,) float64 bbox center
    diag: float            # float bbox diagonal
    Vn: np.ndarray         # (N, 3) float64 normalized: (V - center) / diag
    N: np.ndarray          # (N, 3) float64 per-vertex unit normals
    FN: np.ndarray         # (M, 3) float64 per-face unit normals
    FA: np.ndarray         # (M,) float64 face areas (in normalized coords)


def load_clean_mesh(
    path: str | Path,
    keep_largest_component: bool = True,
    weld_digits: int = 7,
) -> MeshData:
    """Load OBJ/GLB/GLTF, weld duplicate vertices, drop degenerates, optionally keep main component."""
    m = trimesh.load(str(path), force="mesh", process=False)
    V = np.asarray(m.vertices, dtype=np.float64)
    F = np.asarray(m.faces, dtype=np.int64)

    # Exact / near-exact vertex welding (merges UV-split seams)
    bmin, bmax = V.min(axis=0), V.max(axis=0)
    diag = float(np.linalg.norm(bmax - bmin))
    if diag <= 0.0:
        raise ValueError(f"Zero-extent mesh: {path}")
    scale = 10.0 ** weld_digits / diag
    quant = np.round((V - bmin) * scale).astype(np.int64)
    _, uniq_idx, inv = np.unique(quant, axis=0, return_index=True, return_inverse=True)
    V = V[uniq_idx]
    F = inv[F]

    # Remove degenerate triangles (repeated vertex indices or tiny area)
    valid = (F[:, 0] != F[:, 1]) & (F[:, 1] != F[:, 2]) & (F[:, 2] != F[:, 0])
    F = F[valid]
    e1 = V[F[:, 1]] - V[F[:, 0]]
    e2 = V[F[:, 2]] - V[F[:, 0]]
    dbl_area = np.linalg.norm(np.cross(e1, e2), axis=1)
    F = F[dbl_area > 1e-14 * (diag ** 2)]

    # Optionally keep largest connected component (drops micro confetti in AI meshes like nerdy_bear)
    if keep_largest_component and len(F) > 0:
        edges = np.vstack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
        adj = sp.csr_matrix(
            (np.ones(len(edges), dtype=np.int8), (edges[:, 0], edges[:, 1])),
            shape=(len(V), len(V)),
        )
        n_comp, labels = sp.csgraph.connected_components(adj + adj.T, directed=False)
        if n_comp > 1:
            face_comp = labels[F[:, 0]]
            comp_areas = np.bincount(face_comp, weights=dbl_area[dbl_area > 1e-14 * (diag ** 2)][: len(F)], minlength=n_comp)
            main_comp = int(np.argmax(comp_areas))
            F = F[face_comp == main_comp]

    # Compact unreferenced vertices
    used = np.unique(F.ravel())
    remap = np.full(len(V), -1, dtype=np.int64)
    remap[used] = np.arange(len(used), dtype=np.int64)
    V = V[used]
    F = remap[F]

    return make_mesh_data(V, F)


def make_mesh_data(V: np.ndarray, F: np.ndarray) -> MeshData:
    V = np.ascontiguousarray(V, dtype=np.float64)
    F = np.ascontiguousarray(F, dtype=np.int64)
    bmin, bmax = V.min(axis=0), V.max(axis=0)
    center = 0.5 * (bmin + bmax)
    diag = float(np.linalg.norm(bmax - bmin))
    Vn = (V - center) / max(diag, 1e-12)
    e1 = Vn[F[:, 1]] - Vn[F[:, 0]]
    e2 = Vn[F[:, 2]] - Vn[F[:, 0]]
    cross = np.cross(e1, e2)
    dbl = np.linalg.norm(cross, axis=1)
    FA = 0.5 * dbl
    FN = cross / np.maximum(dbl[:, None], 1e-15)
    # Area-weighted vertex normals
    N = np.zeros_like(Vn)
    for k in range(3):
        np.add.at(N, F[:, k], cross)
    nlen = np.linalg.norm(N, axis=1, keepdims=True)
    N = N / np.maximum(nlen, 1e-15)
    return MeshData(V=V, F=F, center=center, diag=diag, Vn=Vn, N=N, FN=FN, FA=FA)


def save_obj_tri(path: str | Path, V: np.ndarray, F: np.ndarray) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as fh:
        for v in V:
            fh.write(f"v {v[0]:.8f} {v[1]:.8f} {v[2]:.8f}\n")
        for f in F:
            fh.write(f"f {int(f[0])+1} {int(f[1])+1} {int(f[2])+1}\n")


def save_obj_poly(path: str | Path, V: np.ndarray, faces: list[list[int]]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as fh:
        for v in V:
            fh.write(f"v {v[0]:.8f} {v[1]:.8f} {v[2]:.8f}\n")
        for f in faces:
            fh.write("f " + " ".join(str(int(i) + 1) for i in f) + "\n")


def load_obj_poly(path: str | Path) -> tuple[np.ndarray, list[list[int]]]:
    verts: list[list[float]] = []
    faces: list[list[int]] = []
    with open(path, "r") as fh:
        for line in fh:
            if line.startswith("v "):
                parts = line.split()
                verts.append([float(parts[1]), float(parts[2]), float(parts[3])])
            elif line.startswith("f "):
                parts = line.split()[1:]
                idx = [int(p.split("/")[0]) - 1 for p in parts]
                if len(idx) >= 3:
                    faces.append(idx)
    return np.asarray(verts, dtype=np.float64), faces


def build_positive_laplacian(Vn: np.ndarray, F: np.ndarray, min_weight: float = 1e-4) -> tuple[sp.csc_matrix, sp.csc_matrix]:
    """Build positive-off-diagonal cotangent stiffness L (PSD, L*1 = 0) and lumped Voronoi/barycentric mass M.

    Clamping negative obtuse cotangent weights to `min_weight` guarantees the discrete Maximum Principle:
    every harmonic solution with Dirichlet BCs has ZERO spurious interior maxima or minima.
    """
    L_raw = igl.cotmatrix(Vn, F)  # libigl convention: positive off-diagonals, negative diagonal
    L_coo = L_raw.tocoo()
    mask = L_coo.row != L_coo.col
    rows = L_coo.row[mask]
    cols = L_coo.col[mask]
    vals = np.maximum(L_coo.data[mask], min_weight)
    n = len(Vn)
    W = sp.csc_matrix((vals, (rows, cols)), shape=(n, n))
    W = 0.5 * (W + W.T)
    deg = np.asarray(W.sum(axis=1)).ravel()
    L_psd = sp.diags(deg, format="csc") - W  # L_psd is positive semi-definite (L_psd * 1 = 0)

    M = igl.massmatrix(Vn, F, igl.MASSMATRIX_TYPE_BARYCENTRIC).tocsc()
    # Guard zero-mass isolated vertices
    mdiag = np.maximum(M.diagonal(), 1e-12)
    M = sp.diags(mdiag, format="csc")
    return L_psd, M


def heat_diffuse(
    L_psd: sp.csc_matrix,
    M: sp.csc_matrix,
    u: np.ndarray,
    sigma: float,
) -> np.ndarray:
    """Implicit backward-Euler heat diffusion (M + t * L) v = M u with t = 0.5 * sigma^2."""
    t = 0.5 * (sigma ** 2)
    A = (M + t * L_psd).tocsc()
    rhs = M @ u
    return sp.linalg.spsolve(A, rhs)


def boundary_vertices(F: np.ndarray, n_verts: int) -> np.ndarray:
    """Return sorted array of vertex indices lying on open boundary edges."""
    e01 = np.sort(F[:, [0, 1]], axis=1)
    e12 = np.sort(F[:, [1, 2]], axis=1)
    e20 = np.sort(F[:, [2, 0]], axis=1)
    all_e = np.vstack([e01, e12, e20])
    keys = all_e[:, 0].astype(np.int64) * n_verts + all_e[:, 1].astype(np.int64)
    uniq, counts = np.unique(keys, return_counts=True)
    bnd_keys = uniq[counts == 1]
    if len(bnd_keys) == 0:
        return np.array([], dtype=np.int64)
    v0 = bnd_keys // n_verts
    v1 = bnd_keys % n_verts
    return np.unique(np.concatenate([v0, v1]))


def vertex_adjacency_list(F: np.ndarray, n_verts: int) -> list[list[int]]:
    nbrs: list[set[int]] = [set() for _ in range(n_verts)]
    for a, b, c in F:
        ia, ib, ic = int(a), int(b), int(c)
        nbrs[ia].add(ib); nbrs[ia].add(ic)
        nbrs[ib].add(ia); nbrs[ib].add(ic)
        nbrs[ic].add(ia); nbrs[ic].add(ib)
    return [sorted(s) for s in nbrs]


def run_cmd_bounded(
    cmd: list[str],
    timeout_s: int = 600,
    mem_bytes: int = 12_000_000_000,
    nice_level: int = 10,
) -> subprocess.CompletedProcess[str]:
    wrapped = [
        "nice", "-n", str(nice_level),
        "timeout", "-s", "KILL", str(timeout_s),
        "prlimit", f"--as={mem_bytes}",
        *cmd,
    ]
    return subprocess.run(wrapped, capture_output=True, text=True, check=False)


def run_fymesher_visibility(
    fymesher_bin: str | Path,
    mesh_path: str | Path,
    scores_path: str | Path,
    dirs: int = 64,
    seed: int = 1,
) -> np.ndarray:
    """Call `fymesher visibility --scores` and return per-face score array (float64)."""
    scores_path = Path(scores_path)
    scores_path.parent.mkdir(parents=True, exist_ok=True)
    if scores_path.exists():
        scores_path.unlink()
    res = run_cmd_bounded(
        [
            str(fymesher_bin), "visibility", str(mesh_path),
            "--dirs", str(dirs), "--seed", str(seed),
            "--weld", "0", "--scores", str(scores_path),
        ],
        timeout_s=300,
    )
    if res.returncode != 0 or not scores_path.exists():
        raise RuntimeError(f"fymesher visibility failed (rc={res.returncode}): {res.stderr[:400]}")
    data = json.loads(scores_path.read_text())
    return np.asarray(data["score"], dtype=np.float64)


def run_fymesher_bench_score(
    fymesher_bin: str | Path,
    ref_path: str | Path,
    cand_path: str | Path,
    samples: int = 100000,
) -> dict[str, Any]:
    res = run_cmd_bounded(
        [
            str(fymesher_bin), "bench-score", str(ref_path), str(cand_path),
            "--samples", str(samples), "--seed", "1", "--json",
        ],
        timeout_s=300,
    )
    if res.returncode != 0:
        raise RuntimeError(f"bench-score failed (rc={res.returncode}): {res.stderr[:400]}")
    return json.loads(res.stdout)


def make_working_tessellations(
    fymesher_bin: str | Path,
    input_path: str | Path,
    out_dir: str | Path,
    name: str,
    base_faces: int = 16000,
    coarse_faces: int = 6000,
    fine_faces: int = 24000,
    noise_rel: float = 0.0015,
    seed: int = 42,
) -> dict[str, Path]:
    """Produce 3 clean tessellations (T0 base, T1 coarse remesh, T2 fine + normal noise) for stability tests."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "T0_base": out_dir / f"{name}_T0_base.obj",
        "T1_coarse": out_dir / f"{name}_T1_coarse.obj",
        "T2_noisy": out_dir / f"{name}_T2_noisy.obj",
    }
    raw = load_clean_mesh(input_path, keep_largest_component=True)
    clean_raw_obj = out_dir / f"{name}_clean_raw.obj"
    save_obj_tri(clean_raw_obj, raw.V, raw.F)

    # T0: base working mesh (if already <= base_faces * 1.15, keep clean_raw directly, else decimate to base_faces)
    if not paths["T0_base"].exists():
        if len(raw.F) <= int(base_faces * 1.15):
            save_obj_tri(paths["T0_base"], raw.V, raw.F)
        else:
            res = run_cmd_bounded(
                [str(fymesher_bin), "decimate", str(clean_raw_obj), "-o", str(paths["T0_base"]),
                 "--target-faces", str(base_faces), "--crease-deg", "45"],
                timeout_s=300,
            )
            if res.returncode != 0 or not paths["T0_base"].exists():
                save_obj_tri(paths["T0_base"], raw.V, raw.F)

    # T1: coarser isotropic remesh (different connectivity + lower density!)
    if not paths["T1_coarse"].exists():
        target_c = min(coarse_faces, max(2400, int(len(raw.F) * 0.6))) if len(raw.F) < 8000 else coarse_faces
        res = run_cmd_bounded(
            [str(fymesher_bin), "remesh", str(paths["T0_base"]), "-o", str(paths["T1_coarse"]),
             "--target-faces", str(target_c), "--iterations", "5", "--feature-angle", "45",
             "--features", "dihedral", "--budget-iterations", "2"],
            timeout_s=300,
        )
        if res.returncode != 0 or not paths["T1_coarse"].exists():
            # Fallback to decimate if remesh refuses open/degenerate edge
            res2 = run_cmd_bounded(
                [str(fymesher_bin), "decimate", str(paths["T0_base"]), "-o", str(paths["T1_coarse"]),
                 "--target-faces", str(target_c), "--crease-deg", "45"],
                timeout_s=300,
            )
            if res2.returncode != 0 or not paths["T1_coarse"].exists():
                save_obj_tri(paths["T1_coarse"], raw.V, raw.F)

    # T2: finer isotropic remesh (or native higher-res) + 0.15% diag Gaussian normal noise
    if not paths["T2_noisy"].exists():
        tmp_fine = out_dir / f"{name}_tmp_fine.obj"
        target_f = fine_faces
        res = run_cmd_bounded(
            [str(fymesher_bin), "remesh", str(paths["T0_base"]), "-o", str(tmp_fine),
             "--target-faces", str(target_f), "--iterations", "4", "--feature-angle", "45",
             "--features", "dihedral", "--budget-iterations", "2"],
            timeout_s=300,
        )
        src_for_noise = tmp_fine if (res.returncode == 0 and tmp_fine.exists()) else paths["T0_base"]
        m_f = load_clean_mesh(src_for_noise, keep_largest_component=True)
        rng = np.random.default_rng(seed)
        sigma = noise_rel * m_f.diag
        V_noisy = m_f.V + rng.normal(0.0, sigma, size=(len(m_f.V), 1)) * m_f.N
        save_obj_tri(paths["T2_noisy"], V_noisy, m_f.F)
        if tmp_fine.exists():
            tmp_fine.unlink()

    return paths
