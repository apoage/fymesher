"""Fast deterministic unit tests for FYM-X1 structure-protected decimation."""
from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("manifold3d", reason="spike dependency `manifold3d` missing: see scripts/spikes/README.md")

import manifold3d as m3d

PROTECT_DIR = Path(__file__).resolve().parent
if str(PROTECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROTECT_DIR))

from detect import detect_structure  # noqa: E402
from mesh_io import (  # noqa: E402
    clip_mesh_halfspace,
    find_fymesher_bin,
    mirror_and_weld_half,
    parse_obj_fast,
    weld_exact_ordered,
    write_obj_fast,
)
from metrics import ReferenceStructureContext, evaluate_structure_metrics  # noqa: E402
from policy import PolicyConfig, compute_budget_split, run_protected_decimation  # noqa: E402


def _make_subdivided_box_with_noise(n_sub: int = 8, noise: float = 0.002, seed: int = 42) -> tuple[np.ndarray, np.ndarray]:
    """Build a watertight subdivided box with slight vertex noise on faces (tests planar + symmetry + crease)."""
    # Build subdivided 6 faces on [-1,1] x [-0.6,0.6] x [-0.5,0.5]
    hx, hy, hz = 1.0, 0.6, 0.5
    grid = np.linspace(-1.0, 1.0, n_sub + 1)
    u, v = np.meshgrid(grid, grid, indexing="ij")
    verts_list, faces_list = [], []
    off = 0
    specs = [
        (lambda a, b: (np.full_like(a, hx), a * hy, b * hz), False),
        (lambda a, b: (np.full_like(a, -hx), a * hy, b * hz), True),
        (lambda a, b: (a * hx, np.full_like(a, hy), b * hz), True),
        (lambda a, b: (a * hx, np.full_like(a, -hy), b * hz), False),
        (lambda a, b: (a * hx, b * hy, np.full_like(a, hz)), False),
        (lambda a, b: (a * hx, b * hy, np.full_like(a, -hz)), True),
    ]
    for fn, flip in specs:
        x, y, z = fn(u, v)
        pts = np.stack([x.ravel(), y.ravel(), z.ravel()], axis=1)
        verts_list.append(pts)
        for i in range(n_sub):
            for j in range(n_sub):
                a = off + i * (n_sub + 1) + j
                b = a + 1
                c = a + (n_sub + 1)
                d = c + 1
                if flip:
                    faces_list.append((a, c, b))
                    faces_list.append((b, c, d))
                else:
                    faces_list.append((a, b, c))
                    faces_list.append((b, d, c))
        off += len(pts)
    V = np.vstack(verts_list)
    F = np.asarray(faces_list, dtype=np.int64)
    V, F, _ = weld_exact_ordered(V, F)
    if noise > 0.0:
        rng = np.random.default_rng(seed)
        diag = float(np.linalg.norm(V.max(0) - V.min(0)))
        V = V + rng.normal(scale=noise * diag, size=V.shape)
    return V, F


def _make_cylinder_mesh(r: float = 0.5, h: float = 1.2, n_seg: int = 48, n_rings: int = 8) -> tuple[np.ndarray, np.ndarray]:
    """Closed watertight subdivided cylinder along Z with multiple axial rings."""
    th = np.linspace(0.0, 2.0 * math.pi, n_seg, endpoint=False)
    zs = np.linspace(-0.5 * h, 0.5 * h, n_rings + 1)
    verts = []
    for z in zs:
        for t in th:
            verts.append((r * math.cos(t), r * math.sin(t), z))
    bot_c = len(verts)
    verts.append((0.0, 0.0, -0.5 * h))
    top_c = len(verts)
    verts.append((0.0, 0.0, 0.5 * h))
    faces = []
    for ri in range(n_rings):
        for si in range(n_seg):
            s2 = (si + 1) % n_seg
            a = ri * n_seg + si
            b = ri * n_seg + s2
            c = (ri + 1) * n_seg + si
            d = (ri + 1) * n_seg + s2
            faces.append((a, b, d))
            faces.append((a, d, c))
    for si in range(n_seg):
        s2 = (si + 1) % n_seg
        faces.append((bot_c, s2, si))
        top_o = n_rings * n_seg
        faces.append((top_c, top_o + si, top_o + s2))
    V, F, _ = weld_exact_ordered(np.asarray(verts, dtype=np.float64), np.asarray(faces, dtype=np.int64))
    return V, F


def _make_repeated_cylinders() -> tuple[np.ndarray, np.ndarray]:
    """4 identical cylinders shifted in XY (tests repetition detection & policy e)."""
    Vc, Fc = _make_cylinder_mesh(r=0.25, h=0.8, n_seg=32, n_rings=4)
    Vs, Fs = [], []
    off = 0
    for dx, dy in ((0.0, 0.0), (1.0, 0.0), (0.0, 1.0), (1.0, 1.0)):
        Vs.append(Vc + np.array([dx, dy, 0.0]))
        Fs.append(Fc + off)
        off += len(Vc)
    V, F, _ = weld_exact_ordered(np.vstack(Vs), np.vstack(Fs))
    return V, F


def _make_asymmetric_organic_blob(seed: int = 9) -> tuple[np.ndarray, np.ndarray]:
    """Smooth lumpy asymmetric organic blob (negative control: 0 planes, 0 cylinders, 0 symmetry)."""
    m = m3d.Manifold.sphere(1.0, 48).to_mesh()
    V = np.asarray(m.vert_properties[:, :3], dtype=np.float64)
    F = np.asarray(m.tri_verts, dtype=np.int64)
    rng = np.random.default_rng(seed)
    K = rng.normal(size=(8, 3)) * 2.2
    ph = rng.uniform(0.0, 2.0 * math.pi, 8)
    amp = rng.uniform(0.05, 0.12, 8)
    scale = np.ones(len(V))
    for a, k, p in zip(amp, K, ph):
        scale += a * np.sin(V @ k + p)
    V = V * scale[:, None] * np.array([1.2, 0.85, 0.7])
    V, F, _ = weld_exact_ordered(V, F)
    return V, F


def test_clip_and_mirror_exact_symmetry():
    V, F = _make_subdivided_box_with_noise(n_sub=4, noise=0.0)
    p0 = np.array([0.0, 0.0, 0.0])
    n = np.array([1.0, 0.0, 0.0])
    Vh, Fh, seam = clip_mesh_halfspace(V, F, p0, n)
    assert len(Fh) > 0 and seam.any()
    assert float(np.min((Vh - p0) @ n)) >= -1e-9
    Vm, Fm = mirror_and_weld_half(Vh, Fh, p0, n)
    assert len(Fm) == 2 * len(Fh)
    # Check exact symmetry: every vertex has an exact mirror in Vm
    from scipy.spatial import cKDTree
    V_ref = Vm - 2.0 * np.outer((Vm - p0) @ n, n)
    d, _ = cKDTree(Vm).query(V_ref)
    assert float(d.max()) < 1e-10


def test_detect_box_cylinder_repeat_and_negative():
    # 1. Subdivided noisy box -> 6 planes, 12 plane-plane lines, 8 3-plane corners, symmetry
    Vb, Fb = _make_subdivided_box_with_noise(n_sub=6, noise=0.001)
    det_b = detect_structure(Vb, Fb)
    assert det_b["coverage"]["n_planes"] == 6
    assert det_b["coverage"]["planar_area_share"] > 0.95
    assert det_b["coverage"]["n_corners_3plane"] == 8
    assert det_b["coverage"]["n_sym_planes"] >= 1
    assert all(pl["min_tris_est"] <= 6 for pl in det_b["planes"])

    # 2. Subdivided cylinder -> 2 planar caps + 1 full cylinder + 2 rim circles
    Vc, Fc = _make_cylinder_mesh(r=0.5, h=1.2, n_seg=48, n_rings=6)
    det_c = detect_structure(Vc, Fc)
    assert det_c["coverage"]["n_planes"] == 2
    assert det_c["coverage"]["n_cylinders"] == 1
    assert det_c["coverage"]["n_rim_circles"] == 2

    # 3. Repeated cylinders -> 1 group with 4 copies
    Vr, Fr = _make_repeated_cylinders()
    det_r = detect_structure(Vr, Fr, enable_symmetry=False, enable_repeat=True)
    assert det_r["coverage"]["n_repeat_groups"] == 1
    assert det_r["coverage"]["n_repeat_instances"] == 4

    # 4. Asymmetric organic blob -> 0 planes, 0 cylinders, 0 rims, 0 symmetry, 0 repeats
    Vo, Fo = _make_asymmetric_organic_blob()
    det_o = detect_structure(Vo, Fo)
    assert det_o["coverage"]["n_planes"] == 0
    assert det_o["coverage"]["n_cylinders"] == 0
    assert det_o["coverage"]["n_rim_circles"] == 0
    assert det_o["coverage"]["n_sym_planes"] == 0
    assert not det_o["coverage"]["has_structure"]


def test_budget_split_monotonic():
    Vc, Fc = _make_cylinder_mesh(r=0.5, h=1.2, n_seg=48, n_rings=6)
    det_c = detect_structure(Vc, Fc, enable_symmetry=False, enable_repeat=False)
    cfg = PolicyConfig.from_name("all")
    a_hi = compute_budget_split(Vc, Fc, det_c, 200, cfg)
    a_lo = compute_budget_split(Vc, Fc, det_c, 48, cfg)
    assert a_hi["eps_rel_diag"] <= a_lo["eps_rel_diag"]
    assert a_hi["cyl_segs"][0] >= a_lo["cyl_segs"][0]


def test_end_to_end_policies_and_organic_invariance(tmp_path: Path):
    cli = find_fymesher_bin()

    # Policy (a) on noisy subdivided box -> much flatter & less wobble than plain QEM;
    # Policy (all) -> exact symmetry (sym_surf_haus_rel < 1e-6) and bounded face count!
    Vb, Fb = _make_subdivided_box_with_noise(n_sub=8, noise=0.0015)
    det_b = detect_structure(Vb, Fb)
    ctx_b = ReferenceStructureContext(Vb, Fb, det_b)
    V_plain, F_plain, _ = run_protected_decimation(cli, Vb, Fb, 40, PolicyConfig.from_name("plain"), tmp_path / "b_plain")
    V_a, F_a, _ = run_protected_decimation(cli, Vb, Fb, 40, PolicyConfig.from_name("a"), tmp_path / "b_a", det=det_b)
    V_prot, F_prot, _ = run_protected_decimation(cli, Vb, Fb, 40, PolicyConfig.from_name("all"), tmp_path / "b_prot", det=det_b)
    m_plain = evaluate_structure_metrics(ctx_b, V_plain, F_plain)
    m_a = evaluate_structure_metrics(ctx_b, V_a, F_a)
    m_prot = evaluate_structure_metrics(ctx_b, V_prot, F_prot)
    assert len(F_a) <= 44 and len(F_prot) <= 44
    assert m_a["planarity_mean_rel"] < 0.5 * m_plain["planarity_mean_rel"]
    assert m_a["planar_wobble_deg"] < 0.5 * m_plain["planar_wobble_deg"]
    assert m_prot["sym_surf_haus_rel"] < 1e-6
    assert m_plain["sym_surf_haus_rel"] > 1e-3

    # Policy (e) on 4 repeated cylinders -> 100% instance-topology identity!
    Vr, Fr = _make_repeated_cylinders()
    det_r = detect_structure(Vr, Fr, enable_symmetry=False, enable_repeat=True)
    ctx_r = ReferenceStructureContext(Vr, Fr, det_r)
    V_re, F_re, _ = run_protected_decimation(cli, Vr, Fr, 256, PolicyConfig.from_name("e"), tmp_path / "r_e", det=det_r)
    m_re = evaluate_structure_metrics(ctx_r, V_re, F_re)
    assert m_re["inst_topo_id"] == 1.0

    # Organic negative: protected must equal plain QEM identically!
    Vo, Fo = _make_asymmetric_organic_blob()
    in_org = tmp_path / "org.obj"
    write_obj_fast(in_org, Vo, Fo)
    out_plain = tmp_path / "org_plain.obj"
    out_prot = tmp_path / "org_prot.obj"
    r1 = subprocess.run(
        [sys.executable, str(PROTECT_DIR / "protect_arm.py"), str(in_org), "--budget", "300",
         "-o", str(out_plain), "--policies", "plain", "--fymesher-bin", str(cli)],
        capture_output=True, text=True, check=True,
    )
    r2 = subprocess.run(
        [sys.executable, str(PROTECT_DIR / "protect_arm.py"), str(in_org), "--budget", "300",
         "-o", str(out_prot), "--policies", "all", "--fymesher-bin", str(cli)],
        capture_output=True, text=True, check=True,
    )
    assert json.loads(r1.stdout)["ok"] and json.loads(r2.stdout)["ok"]
    Vp1, Fp1 = parse_obj_fast(out_plain)
    Vp2, Fp2 = parse_obj_fast(out_prot)
    assert len(Fp1) == len(Fp2) and np.allclose(Vp1, Vp2)


def test_protect_v2_equal_params_and_controls_report(tmp_path: Path):
    from protect_arm_v2 import run_protected_v2

    cli = find_fymesher_bin()
    Vb, Fb = _make_subdivided_box_with_noise(n_sub=8, noise=0.0)
    det_b = detect_structure(Vb, Fb, enable_symmetry=False, enable_repeat=False, enable_rings=False)

    # Default engine is "cli" (equal params across all controls sizes, no size-based switch).
    _, Fo_cli, rep_cli = run_protected_v2(cli, Vb, Fb, 48, tmp_path / "v2_cli", det=det_b)
    assert rep_cli["engine"] == "cli"
    assert rep_cli["decimator_params"] == {
        "engine": "cli",
        "crease_deg": 60.0,
        "crease_weight": 0.5,
        "max_normal_turn_deg": 60.0,
        "min_angle_deg": 0.0,
        "stall_recovery": False,
    }
    assert isinstance(rep_cli["controls_report"], dict) and "budget_reached" in rep_cli["controls_report"]
    assert len(Fo_cli) > 0

    # Explicit qem90 engine populates controls_report from run.json (`step` / `report.detail.controls`).
    _, Fo_q90, rep_q90 = run_protected_v2(cli, Vb, Fb, 48, tmp_path / "v2_q90", det=det_b, engine="qem90")
    assert rep_q90["engine"] == "qem90"
    assert rep_q90["decimator_params"]["max_normal_turn_deg"] == 90.0
    assert isinstance(rep_q90["controls_report"], dict) and "budget_reached" in rep_q90["controls_report"]
    assert len(Fo_q90) > 0
