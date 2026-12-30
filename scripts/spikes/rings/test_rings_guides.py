"""Unit tests for FYM-K2 rings_to_guides.py and guides_metrics.py."""
from __future__ import annotations

import json
import math
import os
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("igl", reason="spike dependency `libigl` missing: see scripts/spikes/README.md")

from common import save_obj_poly, save_obj_tri
from guides_metrics import _build_poly_graph, find_nearest_closed_edge_loop, trace_pure_closed_quad_loops
from rings_to_guides import run_mesh_to_guides, validate_guides_cli
from synth_face import build_synthetic_face


def _get_fymesher_bin() -> Path:
    env_bin = os.environ.get("FYMESHER_BIN")
    if env_bin and Path(env_bin).exists():
        return Path(env_bin)
    pytest.skip("FYMESHER_BIN not set")


def test_rings_to_guides_synth_face_valid_and_prioritized(tmp_path: Path) -> None:
    fym = _get_fymesher_bin()
    V, F, _ = build_synthetic_face(subdivisions=4)
    in_obj = tmp_path / "synth_face.obj"
    save_obj_tri(in_obj, V, F)
    out_g = tmp_path / "synth_face_guides.json"

    res = run_mesh_to_guides(in_obj, fym, out_g, tmp_path / "vis", model_name="synth_face")
    assert res["accepted"] is True
    assert res["validate_rc"] == 0, f"validate-guides failed: {res['validate_out']}"

    vrc, vout = validate_guides_cli(fym, out_g)
    assert vrc == 0
    assert isinstance(vout, dict) and vout.get("valid") is True

    g = json.loads(out_g.read_text())
    assert g["version"] == 1
    assert "symmetry" in g and g["symmetry"]["axis"] == "x"
    exact_loops = [l for l in g["loops"] if l["keep"] == "exact"]
    soft_loops = [l for l in g["loops"] if l["keep"] == "soft"]
    flow_strokes = [s for s in g["strokes"] if s["kind"] == "flow"]
    assert len(exact_loops) >= 6
    assert len(soft_loops) >= 3
    assert len(flow_strokes) >= 12

    # Priorities must be non-increasing in emitted order, and r0 rings strictly outrank r1 rings
    prios = [l["priority"] for l in exact_loops]
    assert prios == sorted(prios, reverse=True)
    r0_prios = [l["priority"] for l in exact_loops if l["id"].endswith("_r0")]
    r1_prios = [l["priority"] for l in exact_loops if l["id"].endswith("_r1")]
    assert r0_prios and r1_prios
    assert min(r0_prios) > max(r1_prios)
    # Paired sockets (eyes) must be top priority
    top = exact_loops[0]
    assert "sock_pair_r0" in top["id"]


def test_rings_to_guides_declines_flat_slab(tmp_path: Path) -> None:
    fym = _get_fymesher_bin()
    # Build a flat rectangular slab (pca_ratio_3 ~ 0.02 < 0.10)
    nx, ny = 24, 24
    xs = np.linspace(-1.0, 1.0, nx)
    ys = np.linspace(-1.0, 1.0, ny)
    verts = []
    for y in ys:
        for x in xs:
            verts.append([x, y, 0.01 * math.sin(3 * x) * math.cos(3 * y)])
    faces = []
    for j in range(ny - 1):
        for i in range(nx - 1):
            a = j * nx + i
            faces.append([a, a + 1, a + nx + 1])
            faces.append([a, a + nx + 1, a + nx])
    in_obj = tmp_path / "flat_slab.obj"
    save_obj_tri(in_obj, np.asarray(verts), np.asarray(faces))

    res = run_mesh_to_guides(in_obj, fym, tmp_path / "slab_g.json", tmp_path / "vis", model_name="flat_slab")
    assert res["accepted"] is False
    assert not (tmp_path / "slab_g.json").exists()


def test_loop_matcher_separates_true_quad_loop_from_staircase() -> None:
    # Build a clean closed quad cylinder (n=24 around, m=8 rows)
    n, m = 24, 8
    verts = []
    for j in range(m + 1):
        z = -0.5 + j / m
        for i in range(n):
            a = 2.0 * math.pi * i / n
            verts.append([0.3 * math.cos(a), 0.3 * math.sin(a), z])
    faces = []
    for j in range(m):
        for i in range(n):
            i2 = (i + 1) % n
            faces.append([j * n + i, j * n + i2, (j + 1) * n + i2, (j + 1) * n + i])
    V = np.asarray(verts, dtype=np.float64)
    diag = float(np.linalg.norm(V.max(axis=0) - V.min(axis=0)))
    adj, ef, h = _build_poly_graph(V, faces)

    # 1) Exact horizontal hoop at row j=4 -> true straight-through quad loop!
    hoop_exact = np.asarray([[0.3 * math.cos(2 * math.pi * i / 48), 0.3 * math.sin(2 * math.pi * i / 48), 0.0] for i in range(48)])
    r_exact = find_nearest_closed_edge_loop(V, faces, adj, ef, h, hoop_exact, diag)
    assert r_exact["found"] is True
    assert r_exact["mean_dist_norm"] < 0.002
    assert r_exact["quad_straight_share"] == 1.0
    assert r_exact["is_clean_quad_loop"] is True

    # 2) Tilted 45-degree ellipse cutting diagonally across the cylinder grid -> staircase!
    hoop_tilt = np.asarray([[0.3 * math.cos(2 * math.pi * i / 48), 0.3 * math.sin(2 * math.pi * i / 48), 0.28 * math.cos(2 * math.pi * i / 48)] for i in range(48)])
    r_tilt = find_nearest_closed_edge_loop(V, faces, adj, ef, h, hoop_tilt, diag)
    assert r_tilt["found"] is True
    assert r_tilt["quad_straight_share"] < 0.65
    assert r_tilt["is_clean_quad_loop"] is False

    # 3) Pure straight-through closed valence-4 loops (interior rows j=1..m-1 = 7 loops!)
    pure_loops = trace_pure_closed_quad_loops(V, faces, adj, ef)
    assert len(pure_loops) == m - 1
    assert all(len(lp) == n for lp in pure_loops)
