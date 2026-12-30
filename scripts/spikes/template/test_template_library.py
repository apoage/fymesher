"""Unit tests for FYM-T2 template library manifest loader, O(N) pre-filter, and seam stitcher.

Zero CLI dependency — run OUTSIDE any cargo lease:
  timeout -s KILL 1800 setsid -w .venv/bin/python -m pytest -q -rs scripts/spikes/template/test_template_library.py < /dev/null
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

SPIKE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SPIKE_DIR))

from common import REPO_ROOT, quads_to_tris
from library import (
    MAX_COMMITTED_TEMPLATE_BYTES,
    compute_mesh_descriptor,
    discover_manifests,
    load_library_template,
    prefilter_manifest,
)
from stitch import stitch_partial_template

TEMPLATES_ROOT = REPO_ROOT / "templates"


def _check_quad_manifold(Q: np.ndarray) -> tuple[int, int]:
    ec: Counter[tuple[int, int]] = Counter()
    for q in Q:
        assert len(set(int(x) for x in q)) == 4, "degenerate quad"
        for k in range(4):
            a, b = int(q[k]), int(q[(k + 1) % 4])
            ec[(min(a, b), max(a, b))] += 1
    nm = sum(1 for c in ec.values() if c > 2)
    bnd = sum(1 for c in ec.values() if c == 1)
    return nm, bnd


def test_all_committed_manifests_valid_under_2mb_and_pure_manifold_quads() -> None:
    manifests = discover_manifests(TEMPLATES_ROOT)
    ids = {m.id for m in manifests}
    expected_ids = {
        "human_head",
        "human_body",
        "hand",
        "stylized_head",
        "quadruped_body",
        "animal_head",
        "foot",
        "primitive_capsule",
        "primitive_rounded_box",
    }
    assert expected_ids.issubset(ids), f"missing templates: {expected_ids - ids}"

    for mf in manifests:
        assert mf.licence in ("CC0-1.0", "MIT", "CC-BY-4.0"), f"unexpected licence for {mf.id}: {mf.licence}"
        assert mf.source_url, f"empty source_url for {mf.id}"
        assert mf.feature_loops, f"no feature_loops for {mf.id}"
        assert "axis" in mf.symmetry_plane
        assert mf.expects, f"empty expects for {mf.id}"

        dir_bytes = sum(p.stat().st_size for p in mf.manifest_dir.rglob("*") if p.is_file())
        assert dir_bytes < MAX_COMMITTED_TEMPLATE_BYTES, f"{mf.id} committed size {dir_bytes} >= 2 MB"

        tpl = load_library_template(mf)
        assert len(tpl.lods) == 3, f"{mf.id} expected 3 LODs, got {len(tpl.lods)}"
        q_counts = [len(lv["Q"]) for lv in tpl.lods]
        assert q_counts[0] < q_counts[1] < q_counts[2], f"{mf.id} LODs not strictly increasing: {q_counts}"
        for lv in tpl.lods:
            nm, _ = _check_quad_manifold(lv["Q"])
            assert nm == 0, f"{mf.id} {lv['name']} has {nm} non-manifold edges"


def test_discover_manifests_class_filter_and_validation(tmp_path: Path) -> None:
    sub = discover_manifests(TEMPLATES_ROOT, classes=["hand", "foot"])
    assert {m.id for m in sub} == {"hand", "foot"}

    bad_dir = tmp_path / "broken_tpl"
    bad_dir.mkdir()
    (bad_dir / "manifest.json").write_text(json.dumps({"schema": "fymesher.template/1", "id": "bad"}), encoding="utf-8")
    with pytest.raises(ValueError, match="missing required fields"):
        discover_manifests(tmp_path)


def test_prefilter_passes_own_templates_and_rejects_flat_slab_and_multipart() -> None:
    manifests = {m.id: m for m in discover_manifests(TEMPLATES_ROOT)}

    # 1. Every committed template's own triangulated LOD2 must pass its OWN pre-filter!
    for tid, mf in manifests.items():
        tpl = load_library_template(mf)
        V2 = tpl.lods[2]["V"]
        F2 = quads_to_tris(tpl.lods[2]["Q"])
        desc = compute_mesh_descriptor(V2, F2, seed=7)
        ok, reasons = prefilter_manifest(mf, desc)
        assert ok, f"template {tid} failed its own pre-filter: {reasons} (desc={desc})"

    # 2. Ultra-flat terrain slab (pca_ratio_3 ~ 0.02) must be rejected by EVERY template!
    gx, gy = np.meshgrid(np.linspace(-1, 1, 20), np.linspace(-1, 1, 20), indexing="ij")
    gz = 0.015 * np.sin(3.0 * gx) * np.cos(3.0 * gy)
    V_slab = np.column_stack([gx.ravel(), gy.ravel(), gz.ravel()])
    F_slab = []
    for i in range(19):
        for j in range(19):
            a = i * 20 + j
            b = a + 1
            c = a + 20
            d = c + 1
            F_slab.append([a, b, d])
            F_slab.append([a, d, c])
    desc_slab = compute_mesh_descriptor(V_slab, np.asarray(F_slab, dtype=np.int32), seed=7)
    for tid, mf in manifests.items():
        ok, reasons = prefilter_manifest(mf, desc_slab)
        assert not ok, f"flat slab falsely passed pre-filter for {tid}"
        assert len(reasons) >= 1

    # 3. 25-component disconnected assembly must be rejected by EVERY template!
    vs_list, fs_list = [], []
    base_v = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]], dtype=np.float64)
    base_f = np.array([
        [0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7],
        [0, 1, 5], [0, 5, 4], [2, 3, 7], [2, 7, 6],
        [0, 4, 7], [0, 7, 3], [1, 2, 6], [1, 6, 5],
    ], dtype=np.int32)
    for ci in range(25):
        off = ci * 8
        shift = np.array([(ci % 5) * 2.5, ((ci // 5) % 5) * 2.5, (ci % 3) * 2.5])
        vs_list.append(base_v + shift)
        fs_list.append(base_f + off)
    desc_multi = compute_mesh_descriptor(np.vstack(vs_list), np.vstack(fs_list), seed=7)
    for tid, mf in manifests.items():
        ok, reasons = prefilter_manifest(mf, desc_multi)
        assert not ok, f"25-component assembly falsely passed pre-filter for {tid}"
        assert any("components" in r for r in reasons)

    # 4. Open mesh with boundary edges must yield genus_est=None (never miscount holes as handles!)
    head_tpl = load_library_template(manifests["human_head"])
    desc_open = compute_mesh_descriptor(head_tpl.lods[1]["V"], quads_to_tris(head_tpl.lods[1]["Q"]), seed=7)
    assert desc_open["boundary_edges"] > 0
    assert desc_open["genus_est"] is None


def test_stitch_partial_template_zero_gap_zero_tjunctions_zero_flips() -> None:
    """Synthetic partial-fit test (no CLI): capsule top half covered by template, bottom half is remainder."""
    manifests = {m.id: m for m in discover_manifests(TEMPLATES_ROOT)}
    cap = load_library_template(manifests["primitive_capsule"])
    V_hi = cap.lods[2]["V"]
    Q_hi = cap.lods[2]["Q"]
    F_in = quads_to_tris(Q_hi)

    # Simulate partial template covering ONLY the top half (y > -0.02) on LOD1
    V_l1 = cap.lods[1]["V"]
    Q_l1 = cap.lods[1]["Q"]
    # Keep only upper-half quads of LOD1 so lower half of V_hi is unexplained remainder
    top_q = Q_l1[V_l1[Q_l1, 1].mean(axis=1) > 0.02]
    used = np.unique(top_q)
    rm = np.full(len(V_l1), -1, dtype=np.int32)
    rm[used] = np.arange(len(used), dtype=np.int32)
    V_tpl_part = V_l1[used].copy()
    Q_tpl_part = rm[top_q].astype(np.int32)

    st = stitch_partial_template(
        V_hi,
        F_in,
        V_tpl_part,
        Q_tpl_part,
        scale_tpl=1.0,
        budget_tris=2000,
        fymesher_bin=None,  # CLI-free test
    )
    assert st["stitched"] is True, f"stitch failed: {st}"
    wq = st["weld_quality"]
    assert wq["t_junctions"] == 0, f"T-junctions on seam: {wq}"
    assert wq["seam_non_manifold_edges"] == 0, f"non-manifold seam edges: {wq}"
    assert wq["seam_orientation_conflicts"] == 0, f"orientation conflicts: {wq}"
    assert wq["flipped_faces"] == 0, f"flipped seam faces: {wq}"
    assert wq["post_weld_gap_max_rel"] == 0.0, f"post-weld gap > 0: {wq}"
    assert st["template_quads"] > 100 and st["remainder_tris"] > 100
