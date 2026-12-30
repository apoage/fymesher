"""Unit & acceptance tests for FYM-T1 template-as-function spike.

Run OUTSIDE any cargo lease:
  timeout -s KILL 1800 setsid -w .venv/bin/python -m pytest -q -rs scripts/spikes/template/test_template_spike.py < /dev/null
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

SPIKE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SPIKE_DIR))

from common import assert_safe_output_path, quads_to_tris, read_obj_polygons, write_obj_polygons
from fitter import fit_template_to_mesh, load_template
from template_arm import run_arm


def _templates_dir() -> Path:
    d = Path(os.environ.get("TMPDIR", "/tmp")) / "templates"
    if not (d / "head_ict.npz").is_file() or not (d / "body_makehuman.npz").is_file():
        pytest.skip(f"templates not built under {d}; run build_templates.py first")
    return d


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


def test_template_lods_are_pure_manifold_quads() -> None:
    tdir = _templates_dir()
    head = load_template(tdir / "head_ict.npz")
    body = load_template(tdir / "body_makehuman.npz")

    assert len(head.lods) >= 3
    assert len(body.lods) >= 3

    for lv in head.lods:
        nm, _ = _check_quad_manifold(lv["Q"])
        assert nm == 0, f"head {lv['name']} has non-manifold edges: {nm}"
    assert head.lods[0]["Q"].shape[0] < head.lods[1]["Q"].shape[0] < head.lods[2]["Q"].shape[0]

    for lv in body.lods:
        nm, bnd = _check_quad_manifold(lv["Q"])
        assert nm == 0 and bnd == 0, f"body {lv['name']} not closed manifold: nm={nm}, bnd={bnd}"
    assert body.lods[0]["Q"].shape[0] < body.lods[1]["Q"].shape[0] < body.lods[2]["Q"].shape[0]


def test_rotated_template_accepted_and_box_declined(tmp_path: Path) -> None:
    tdir = _templates_dir()
    head = load_template(tdir / "head_ict.npz")
    # Build a synthetic rotated + scaled + slightly morphed head mesh (different scale & arbitrary 3D pose)
    V2 = head.lods[2]["V"].copy()
    Q2 = head.lods[2]["Q"]
    assert head.shape_basis is not None
    V_morph = V2 + 0.6 * head.shape_basis[0] - 0.4 * head.shape_basis[1]
    R_gt = Rotation.from_euler("xyz", (42.0, -115.0, 28.0), degrees=True).as_matrix()
    V_in = (V_morph @ R_gt.T) * 23.5 + np.array([4.0, -7.0, 2.0])
    F_in = quads_to_tris(Q2)

    res_pos = fit_template_to_mesh(head, V_in, F_in, seed=7)
    assert res_pos["accepted"], f"rotated head declined unexpectedly: {res_pos['decline_reasons']} {res_pos['metrics']}"
    assert res_pos["metrics"]["final_core_med"] < 0.01

    # Negative control: plain axis-aligned box must be declined!
    box_v = np.array([
        [0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0],
        [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1],
    ], dtype=np.float64)
    box_f = np.array([
        [0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7],
        [0, 1, 5], [0, 5, 4], [2, 3, 7], [2, 7, 6],
        [0, 4, 7], [0, 7, 3], [1, 2, 6], [1, 6, 5],
    ], dtype=np.int32)
    res_neg = fit_template_to_mesh(head, box_v, box_f, seed=7)
    assert not res_neg["accepted"], f"box falsely accepted as head: {res_neg['metrics']}"


def test_template_arm_writes_only_in_outdir_and_refuses_unsafe(tmp_path: Path) -> None:
    tdir = _templates_dir()
    head = load_template(tdir / "head_ict.npz")
    in_obj = tmp_path / "in_head.obj"
    write_obj_polygons(in_obj, head.lods[2]["V"] * 10.0, quads_to_tris(head.lods[2]["Q"]))

    out_dir = tmp_path / "out"
    out_obj = out_dir / "fitted.obj"
    rep = out_dir / "report.json"
    payload = run_arm(
        in_obj,
        budget_tris=6000,
        out_obj=out_obj,
        template_mode="head",
        templates_dir=tdir,
        report_path=rep,
    )
    assert payload["accepted"] is True
    assert out_obj.is_file()
    assert rep.is_file()
    V_o, F_o = read_obj_polygons(out_obj)
    assert len(V_o) > 0 and all(len(f) == 4 for f in F_o)

    # Safety guard refuses writing into read-only bench cache or repo crates/
    with pytest.raises(ValueError):
        assert_safe_output_path(Path.home() / ".cache" / "fymesher-bench" / "evil.obj")
    with pytest.raises(ValueError):
        assert_safe_output_path(SPIKE_DIR.parents[2] / "crates" / "evil.obj")
